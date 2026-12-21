"""Qdrant Edge, plain f32 HNSW (m = 16, no quantization), cosine. `build` writes `SEGMENTS`
contiguous slices with `optimize()` after each; `add` and `delete` only upsert / delete
(tombstones), and `compact` is `optimize()` (vacuum at 1% deleted, any segment size)."""

from __future__ import annotations

import shutil
from pathlib import Path

import qdrant_edge as qe

from . import F32, I64, Hits

SEGMENTS = 4
M = 16
EF_CONSTRUCT = 128
HNSW_EF = 128
BATCH = 4000


def config(dim: int, threads: int) -> qe.EdgeConfig:
    return qe.EdgeConfig(
        vectors=qe.EdgeVectorParams(size=dim, distance=qe.Distance.Cosine),
        hnsw_config=qe.HnswIndexConfig(m=M, ef_construct=EF_CONSTRUCT, full_scan_threshold=0,
                                       max_indexing_threads=threads),
        # indexing_threshold in KB: the 10 MB default leaves segments of a few MB as plain full scan.
        optimizers=qe.EdgeOptimizersConfig(default_segment_number=SEGMENTS, deleted_threshold=0.01,
                                           vacuum_min_vector_number=1, indexing_threshold=1),
        max_search_threads=threads,
        search_pool_core=None,
    )


class Qdrant:
    name = "Qdrant Edge HNSW"

    def __init__(self, threads: int, workdir: Path) -> None:
        self.threads, self.workdir = threads, workdir
        self.dir: Path | None = None
        self.dim = 0
        self._shard: qe.EdgeShard | None = None
        self.params = qe.SearchParams(hnsw_ef=HNSW_EF)

    @property
    def shard(self) -> qe.EdgeShard:
        if self._shard is None:
            raise RuntimeError("no shard: call build or load first")
        return self._shard

    def build(self, D: F32, ids: I64) -> None:
        self.dir, self.dim = self.workdir / f"shard{len(list(self.workdir.iterdir()))}", D.shape[1]
        self._shard = qe.EdgeShard.create(str(self.dir), config(self.dim, self.threads))
        bounds = [len(D) * j // SEGMENTS for j in range(SEGMENTS + 1)]
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            self.add(D[lo:hi], ids[lo:hi])
            self.shard.optimize()
        info = self.shard.info()
        if info.indexed_vectors_count != len(D) or info.segments_count != SEGMENTS:
            raise RuntimeError(f"HNSW covers {info.indexed_vectors_count} of {len(D)} points "
                               f"({info.segments_count} segments)")

    def add(self, D: F32, ids: I64) -> None:
        for s in range(0, len(D), BATCH):
            pts = [qe.Point(id=int(i), vector=v.tolist()) for i, v in zip(ids[s : s + BATCH], D[s : s + BATCH], strict=True)]
            self.shard.update(qe.UpdateOperation.upsert_points(pts))

    def delete(self, ids: I64) -> None:
        self.shard.update(qe.UpdateOperation.delete_points([int(i) for i in ids]))

    def compact(self) -> None:
        self.shard.optimize()

    def _req(self, q: F32, k: int) -> qe.QueryRequest:
        return qe.QueryRequest(query=qe.Query.Nearest(q.tolist()), limit=k, params=self.params,
                               with_payload=False, with_vector=False)

    def search(self, Q: F32, k: int, batch: bool) -> Hits:
        if batch:
            rows = self.shard.query_batch(qe.QueryBatchRequest([self._req(q, k) for q in Q]))
        else:
            rows = [self.shard.query(self._req(q, k)) for q in Q]
        return Hits([[_int_id(p.id) for p in r] for r in rows], [[float(p.score) for p in r] for r in rows])

    def save(self, path: Path) -> None:
        if self.dir is None:
            raise RuntimeError("no shard directory")
        self.shard.flush()
        self.shard.close()
        self._shard = None
        path.mkdir()
        shutil.copytree(self.dir, path / "shard")
        (path / "dim").write_text(str(self.dim))

    def load(self, path: Path) -> None:
        self.dir, self.dim = path / "shard", int((path / "dim").read_text())
        self._shard = qe.EdgeShard.load(str(self.dir), config(self.dim, self.threads))

    def state_hash(self) -> str | None:
        return None


def _int_id(pid: object) -> int:
    if not isinstance(pid, int):
        raise TypeError(f"point id {pid!r} is not an integer")
    return pid


def make(threads: int, workdir: Path) -> Qdrant:
    return Qdrant(threads, workdir)
