"""Qdrant 1.20 native server (gRPC) and Qdrant Edge (in-process), with one set of index settings:
HNSW m=32 ef_construct=128, INT8 scalar quantization quantile 0.99 kept in RAM; searches use
hnsw_ef=128 with 3x FP32 re-score, or exact FP32 (quantized copy ignored: `exact=True` alone
still scores a quantized collection with its INT8 copy).

Server: every thread pool capped at the core budget, storage under bench/cache/idx/qdrant_<suite>, a
collection is reused when its recipe and point count match, and no engine is returned before the
collection is settled (`wait_ready`). Requests ask for ids only. Edge: `segments` data segments
(default `cores`): Edge searches one segment per search-pool thread and serves concurrent `query`
callers about one at a time, so a block goes through native `query_batch`. A budget of 1 core opens
a 1-segment shard, a different graph from the N-segment one: `edge_shard(one_core=True)` builds both
with all cores.

Payload indexes add links to an HNSW graph, so a graph built with them is not comparable with a
plain one on unfiltered queries. Rows name the indexed fields in `payload_indexes`.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from .. import cache
from ..cores import max_cores
from ..provenance import QDRANT_BIN
from ..types import F32, BuildInfo, Capabilities, Cond, Dataset, Exactness, Filter, Payload
from . import Engine

RECIPE = "m32-efc128-int8q0.99ram-pidx-before-points"  # change with any setting below
HNSW_EF = 128
OVERSAMPLING = 3.0
# Qdrant flushes segments every 5 s (`flush_interval_sec`), not on SIGTERM. A server stopped sooner
# after a build replays its log at the next start into extra, partly unindexed segments.
FLUSH_WAIT_S = 15.0


def server_env(n: int) -> dict[str, str]:
    """Environment for a Qdrant server inside an `n`-core budget. Background indexing runs while
    the client still sends points, so the optimizer gets `n - 1` cores."""
    env = dict(os.environ)
    bg = str(max(1, n - 1))
    env.update({
        "QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS": str(n),
        "QDRANT__STORAGE__PERFORMANCE__MAX_OPTIMIZATION_THREADS": bg,
        "QDRANT__STORAGE__PERFORMANCE__OPTIMIZER_CPU_BUDGET": bg,
        "QDRANT__SERVICE__MAX_WORKERS": str(n),
        "QDRANT__TELEMETRY_DISABLED": "true",
    })
    return env


def storage_dir(suite: str) -> Path:
    """The cached Qdrant storage of one suite."""
    return cache.INDEX_CACHE / f"qdrant_{suite}"


class Server:
    """A native Qdrant server started inside the core budget; `client` speaks gRPC. The server
    loads every collection under `storage` at startup (vectors in RAM), so each suite passes its
    own `storage_dir(suite)`: a shared directory makes every later server hold every earlier
    suite's collections."""

    def __init__(self, cores: int, http_port: int = 16333, grpc_port: int = 16334, *, storage: Path) -> None:
        from qdrant_client import QdrantClient

        if not QDRANT_BIN.exists():
            raise FileNotFoundError(f"Qdrant binary not found at {QDRANT_BIN}")
        for port in (http_port, grpc_port):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:  # a leftover server, outside the budget
                    raise RuntimeError(f"port {port} already in use (stale Qdrant?)")
        storage.mkdir(parents=True, exist_ok=True)
        env = server_env(cores) | {
            "QDRANT__STORAGE__STORAGE_PATH": str(storage),
            "QDRANT__SERVICE__HTTP_PORT": str(http_port),
            "QDRANT__SERVICE__GRPC_PORT": str(grpc_port),
        }
        self.log: IO[bytes] = tempfile.TemporaryFile(mode="w+b")
        self.proc = subprocess.Popen([str(QDRANT_BIN)], env=env, stdout=self.log, stderr=subprocess.STDOUT)
        atexit.register(self._kill)
        deadline = time.perf_counter() + 180.0
        self._wait(lambda: urllib.request.urlopen(f"http://127.0.0.1:{http_port}/readyz", timeout=2.0).status == 200,
                   deadline, "HTTP /readyz")
        self.client = QdrantClient(host="127.0.0.1", port=http_port, grpc_port=grpc_port, prefer_grpc=True, timeout=180)
        self._wait(lambda: self.client.get_collections() is not None, deadline, "gRPC")
        pings = []
        for i in range(55):
            t0 = time.perf_counter()
            self.client.get_collections()
            if i >= 5:
                pings.append((time.perf_counter() - t0) * 1e3)
        pings.sort()
        self.ping = {"grpc_ping_mean_ms": sum(pings) / len(pings), "grpc_ping_median_ms": pings[len(pings) // 2]}

    def _kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()

    def _tail(self) -> str:
        self.log.flush()
        self.log.seek(0)
        return "\n".join(self.log.read().decode("utf-8", errors="replace").splitlines()[-30:])

    def _wait(self, ok: Callable[[], bool], deadline: float, what: str) -> None:
        while True:
            if (rc := self.proc.poll()) is not None:
                raise RuntimeError(f"Qdrant exited early (rc={rc}):\n{self._tail()}")
            try:
                if ok():
                    return
            except Exception:
                pass
            if time.perf_counter() > deadline:
                tail = self._tail()
                self.stop()
                raise RuntimeError(f"Qdrant {what} not ready within 180 s:\n{tail}")
            time.sleep(0.1)

    def stop(self) -> None:
        if hasattr(self, "client"):
            self.client.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def wait_ready(client: Any, col: str, min_indexed: int = 0, timeout_s: float = 600.0) -> dict[str, Any]:
    """Return once `col` is settled: status GREEN or GREY (optimizations pending until the next
    update, the state after a restart), optimizer ok, `indexed_vectors_count >= min_indexed`.
    Raises on timeout or an optimizer error."""
    from qdrant_client import models

    deadline = time.perf_counter() + timeout_s
    while True:
        info = client.get_collection(col)
        opt = info.optimizer_status
        if isinstance(opt, models.OptimizersStatusOneOf1):
            raise RuntimeError(f"Qdrant {col} optimizer error: {opt.error}")
        indexed = info.indexed_vectors_count or 0
        if info.status != models.CollectionStatus.YELLOW and opt == models.OptimizersStatusOneOf.OK and indexed >= min_indexed:
            return {"status": str(getattr(info.status, "value", info.status)), "optimizer_status": "ok",
                    "points_count": info.points_count, "indexed_vectors_count": indexed,
                    "min_indexed": min_indexed, "segments_count": info.segments_count}
        if time.perf_counter() > deadline:
            raise RuntimeError(f"Qdrant {col} not ready after {timeout_s:.0f}s: status={info.status} "
                               f"optimizer={opt} indexed={indexed} < {min_indexed}")
        time.sleep(0.05)


INDEXING_THRESHOLD_B = 10_000 * 1024  # Qdrant's default `indexing_threshold` (KB of FP32 vectors)


def min_indexed(n: int, dim: int) -> int:
    """HNSW coverage required before timing. When every auto-sized segment (one per server CPU,
    not per budget core) holds at least twice `INDEXING_THRESHOLD_B`, all points except one
    appendable segment below the threshold, which Qdrant never indexes and searches by full
    scan; else 0 (small corpora stay plain segments)."""
    if n * dim * 4 / (os.cpu_count() or 1) < 2 * INDEXING_THRESHOLD_B:
        return 0
    return n - INDEXING_THRESHOLD_B // (dim * 4)


def _dist(metric: str, edge: bool = False) -> Any:
    if edge:
        import qdrant_edge as qe

        return {"cosine": qe.Distance.Cosine, "l2": qe.Distance.Euclid, "dot": qe.Distance.Dot}[metric]
    from qdrant_client import models

    return {"cosine": models.Distance.COSINE, "l2": models.Distance.EUCLID, "dot": models.Distance.DOT}[metric]


def hnsw_config(m: int = 32, payload_m: int | None = None) -> Any:
    from qdrant_client import models

    return models.HnswConfigDiff(m=m, ef_construct=128, payload_m=payload_m)


def int8() -> Any:
    """INT8 scalar quantization, quantile 0.99, kept in RAM (the Qdrant Edge settings too)."""
    from qdrant_client import models

    return models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
        type=models.ScalarType.INT8, quantile=0.99, always_ram=True))


LAYOUT = ("segments_count", "indexed_vectors_count")


def cached(client: Any, col: str, n: int, build: Callable[[], None], cores: int,
           need: int = 0) -> tuple[float, int | None, dict[str, Any]]:
    """`(build_s, build_threads, wait_ready state)` of `col`: reused when a `build()` with this
    `RECIPE` completed with `n` points and it still has the segments and indexed vectors it had then,
    else rebuilt. Returns once `wait_ready(need)` holds and, after a build, the segments are on disk
    (`FLUSH_WAIT_S`, not part of `build_s`)."""
    meta = cache.meta_path(f"qdrant_{col}")
    if meta.exists() and client.collection_exists(col) and client.count(col, exact=True).count == n:
        info = json.loads(meta.read_text())
        if info.get("recipe") == RECIPE:  # a restarted server may still be optimizing segments
            state = wait_ready(client, col, need)
            changed = {k: (info[k], state[k]) for k in LAYOUT if k in info and info[k] != state[k]}
            if not changed:
                return info["build_s"], info.get("build_threads"), state
            print(f"[cache] rebuilding {col}: (built, reopened) differ in {changed}", file=sys.stderr, flush=True)
    if client.collection_exists(col):
        client.delete_collection(col)
    cache.warn_1t_build(f"qdrant_{col}", cores)
    t0 = time.perf_counter()
    build()
    state = wait_ready(client, col, need)
    build_s = time.perf_counter() - t0
    time.sleep(FLUSH_WAIT_S)
    meta.write_text(json.dumps({"build_s": build_s, "build_threads": cores, "recipe": RECIPE,
                                **{k: state[k] for k in LAYOUT}}))
    return build_s, cores, state


def collection(srv: Server, ds: Dataset, col: str, cores: int, indexes: Mapping[str, str] | None = None,
               quantized: bool = True, hnsw: bool = True, batch: int = 2000, tenant: str | None = None,
               m: int = 32, payload_m: int | None = None) -> tuple[BuildInfo, dict[str, Any]]:
    """Create (or reuse) `col` with the shared settings, payload indexes created before any
    point (Qdrant links payload-aware HNSW edges only for fields indexed when a segment's graph is
    built), points uploaded from this process. `tenant` names a keyword field indexed with
    `is_tenant=True`; `m = 0, payload_m = 16` is Qdrant's multitenancy layout (as in
    `edge_shard`). Returns once `wait_ready` holds."""
    from qdrant_client import models

    c = srv.client

    def build() -> None:
        c.create_collection(
            col, vectors_config=models.VectorParams(size=ds.dim, distance=_dist(ds.metric), on_disk=False),
            hnsw_config=hnsw_config(m, payload_m) if hnsw else models.HnswConfigDiff(m=0),
            quantization_config=int8() if quantized else None,
        )
        kinds = {"integer": models.PayloadSchemaType.INTEGER, "keyword": models.PayloadSchemaType.KEYWORD}
        for f, kind in (indexes or {}).items():
            schema = (models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)
                      if f == tenant else kinds[kind])
            c.create_payload_index(col, f, schema, wait=True)
        for s in range(0, ds.n, batch):
            e = min(ds.n, s + batch)
            pl = None if ds.payloads is None else [dict(p) for p in ds.payloads[s:e]]
            # parallel=1: client worker processes would sit outside the core budget
            c.upload_collection(col, vectors=ds.D[s:e], payload=pl, ids=list(range(s, e)), parallel=1, wait=True)

    s, bt, state = cached(c, col, ds.n, build, cores, min_indexed(ds.n, ds.dim) if hnsw else 0)
    return BuildInfo(s, bt, _ram(ds, quantized), "EST", {"payload_indexes": sorted(indexes or ())}), state


def _ram(ds: Dataset, quantized: bool) -> float:
    return (ds.D.nbytes + (ds.n * ds.dim if quantized else 0)) / 1e6


def _models(edge: bool) -> Any:
    """`qdrant_edge` or `qdrant_client.models`: the same condition and parameter classes."""
    import importlib

    return importlib.import_module("qdrant_edge" if edge else "qdrant_client.models")


def _cond(c: Cond, edge: bool) -> Any:
    m = _models(edge)
    c = c.numeric()
    if c.op == "eq":
        return m.FieldCondition(key=c.key, match=m.MatchValue(value=c.value))
    if c.op == "in":
        vals = list(c.value) if isinstance(c.value, tuple) else [c.value]
        return m.FieldCondition(key=c.key, match=m.MatchAny(any=vals))
    rng = m.RangeFloat if edge else m.Range
    return m.FieldCondition(key=c.key, range=rng(**{c.op: c.value}))


def native_filter(flt: Filter, edge: bool = False) -> Any:
    if flt.is_none:
        return None
    m = _models(edge)
    return m.Filter(must=[_cond(c, edge) for c in flt.must] or None,
                    should=[_cond(c, edge) for c in flt.any_of] or None)


def params(exact: bool = False, rescore: bool = True, ef: int = HNSW_EF, edge: bool = False) -> Any:
    """Exact FP32, or HNSW over the INT8 copy with (`rescore`) `OVERSAMPLING`x FP32 re-score."""
    m = _models(edge)
    if exact:
        return m.SearchParams(exact=True, quantization=m.QuantizationSearchParams(ignore=True))
    q = (m.QuantizationSearchParams(rescore=True, oversampling=OVERSAMPLING) if rescore
         else m.QuantizationSearchParams(rescore=False))
    return m.SearchParams(hnsw_ef=ef, quantization=q)


def _caps(exact: bool, rescore: bool, threads: str, storage: Any, method: str) -> Capabilities:
    ex: Exactness = "exact_fp32" if exact else ("ann_rescore" if rescore else "ann")
    g = "Exact FP32" if exact else ("No (heuristic)" if rescore else "No (ANN+INT8)")
    return Capabilities(ex, g, threads, storage, batch_method=method, reads="scan" if exact else (OVERSAMPLING if rescore else 0.0))


class ServerEngine(Engine[Any]):
    """`query_points` (Q = 1) or `query_batch_points` (Q > 1) over gRPC; requests built in `prepare`."""

    def __init__(self, srv: Server, col: str, label: str, build: BuildInfo, state: Mapping[str, Any],
                 exact: bool = False, rescore: bool = True) -> None:
        super().__init__(label, _caps(exact, rescore, "srv", "server", "query_batch_points (gRPC)"),
                         build, {"qdrant_state": dict(state)}, family="qdrant_srv")
        self.c, self.col, self.sp = srv.client, col, params(exact, rescore)
        self._f: dict[str, Any] = {}

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Any:
        from qdrant_client import models

        f = self._f.setdefault(flt.name, native_filter(flt))
        return [models.QueryRequest(query=q.tolist(), limit=k, params=self.sp, filter=f,
                                    with_payload=False, with_vector=False) for q in Qb]

    def run(self, req: Any) -> list[list[int]]:
        if len(req) == 1:
            r = req[0]
            res = self.c.query_points(self.col, query=r.query, limit=r.limit, search_params=r.params,
                                      query_filter=r.filter, with_payload=False, with_vectors=False)
            return [[int(p.id) for p in res.points]]
        return [[int(p.id) for p in r.points] for r in self.c.query_batch_points(self.col, requests=req)]


# --- Qdrant Edge --------------------------------------------------------------------------------


def edge_shard(ds: Dataset, key: str, cores: int, indexes: Mapping[str, str] | None = None,
               segments: int | None = None, batch: int = 4000, tenant: str | None = None,
               m: int = 32, payload_m: int | None = None, one_core: bool = False) -> tuple[Any, BuildInfo, int]:
    """Edge shard with the server's settings, `cores` search and indexing threads, `segments`
    (default `cores`) data segments built as contiguous slices with `optimize()` after each
    (`default_segment_number = segments` keeps the merge optimizer from joining them). Cached
    under `edge<version>_<key>_seg<segments>`. `tenant` names a keyword field indexed with
    `is_tenant=True`; `m = 0, payload_m = 16` is Qdrant's multitenancy layout (no global graph,
    one HNSW graph per value of each indexed keyword). `one_core` first builds, with `cores`
    threads, the 1-segment shard that the 1-core budget opens under the same `key`. Returns
    `(shard, build, segments_count)`; the count includes Edge's empty appendable segment."""
    from importlib.metadata import version

    import qdrant_edge as qe

    if one_core and cores > 1:
        edge_shard(ds, key, cores, indexes, 1, batch, tenant, m, payload_m)[0].close()
    segments = cores if segments is None else segments
    extra = {"payload_indexes": sorted(indexes or ())}
    cfg = qe.EdgeConfig(
        vectors=qe.EdgeVectorParams(size=ds.dim, distance=_dist(ds.metric, edge=True)),
        hnsw_config=qe.HnswIndexConfig(m=m, ef_construct=128, full_scan_threshold=10_000, max_indexing_threads=cores,
                                       payload_m=payload_m),
        quantization_config=qe.ScalarQuantizationConfig(type=qe.ScalarType.Int8, quantile=0.99, always_ram=True),
        optimizers=qe.EdgeOptimizersConfig(default_segment_number=segments),
        max_search_threads=cores,
        search_pool_core=None,  # an int pins the whole search pool to that one core
    )
    layout = ("" if tenant is None else f"_ten-{tenant}") + ("" if (m, payload_m) == (32, None) else f"_m{m}pm{payload_m}")
    path = cache.INDEX_CACHE / f"edge{version('qdrant-edge-py')}_{key}{layout}_seg{segments}"
    meta = cache.INDEX_CACHE / f"{path.name}.json"
    ram = (ds.D.nbytes + ds.n * ds.dim) / 1e6
    if meta.exists():
        info = json.loads(meta.read_text())
        shard = qe.EdgeShard.load(str(path), cfg)
        return shard, BuildInfo(info["build_s"], info.get("build_threads"), ram, "EST", extra), int(shard.info().segments_count)
    shutil.rmtree(path, ignore_errors=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache.warn_1t_build(path.name, cores if cores < max_cores() else None)
    t0 = time.perf_counter()
    shard = qe.EdgeShard.create(str(path), cfg)
    kinds = {"integer": qe.PayloadSchemaType.Integer, "keyword": qe.PayloadSchemaType.Keyword}
    for f, kind in (indexes or {}).items():
        schema = qe.KeywordIndexParams(is_tenant=True) if f == tenant else kinds[kind]
        shard.update(qe.UpdateOperation.create_field_index(f, schema))
    bounds = [ds.n * j // segments for j in range(segments + 1)]
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        for s in range(lo, hi, batch):
            pts = [qe.Point(id=i, vector=ds.D[i].tolist(),
                            payload=None if ds.payloads is None else dict(ds.payloads[i]))
                   for i in range(s, min(hi, s + batch))]
            shard.update(qe.UpdateOperation.upsert_points(pts))
        shard.optimize()
    build_s = time.perf_counter() - t0
    shard.flush()
    segs = int(shard.info().segments_count)
    meta.write_text(json.dumps({"build_s": build_s, "build_threads": cores, "segments": segs}))
    return shard, BuildInfo(build_s, cores, ram, "EST", extra), segs


class EdgeEngine(Engine[Any]):
    """`query` (Q = 1) or native `query_batch(QueryBatchRequest)` (Q > 1)."""

    def __init__(self, shard: Any, label: str, build: BuildInfo, cores: int, segments: int,
                 exact: bool = False, rescore: bool = True) -> None:
        super().__init__(label, _caps(exact, rescore, f"{cores}T", "ram", "query_batch(QueryBatchRequest)"),
                         build, {"edge_segments": segments}, family="qdrant_edge")
        self.shard, self.sp = shard, params(exact, rescore, edge=True)
        self._f: dict[str, Any] = {}

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Any:
        import qdrant_edge as qe

        f = self._f.setdefault(flt.name, native_filter(flt, edge=True))
        reqs = [qe.QueryRequest(query=qe.Query.Nearest(q.tolist()), limit=k, params=self.sp, filter=f,
                                with_payload=False, with_vector=False) for q in Qb]
        return reqs[0] if len(reqs) == 1 else qe.QueryBatchRequest(reqs)

    def run(self, req: Any) -> list[list[int]]:
        import qdrant_edge as qe

        if isinstance(req, qe.QueryRequest):
            return [[int(p.id) for p in self.shard.query(req)]]
        return [[int(p.id) for p in row] for row in self.shard.query_batch(req)]


def payload_kinds(payloads: Sequence[Payload], fields: Sequence[str]) -> dict[str, str]:
    """"integer" or "keyword" per field, from the first payload."""
    return {f: "integer" if isinstance(payloads[0][f], int) else "keyword" for f in fields}
