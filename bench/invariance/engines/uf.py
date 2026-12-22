"""ultrafine `VerifiedStore`, cosine, f32 ingest. Scores are `raw_score` (not the clamped
`score`). Ties are in integer id order."""

from __future__ import annotations

from pathlib import Path

from ultrafine_vec import VerifiedStore

from . import F32, I64, Hits


class Uf:
    name = "ultrafine"

    def __init__(self, threads: int) -> None:
        self.threads = threads
        self._st: VerifiedStore | None = None

    @property
    def st(self) -> VerifiedStore:
        if self._st is None:
            raise RuntimeError("no store: call build or load first")
        return self._st

    def build(self, D: F32, ids: I64) -> None:
        self._st = VerifiedStore.in_memory(dim=D.shape[1], metric="cosine", threads=self.threads)
        self.add(D, ids)

    def add(self, D: F32, ids: I64) -> None:
        self.st.upsert(D, ids=ids.tolist())

    def delete(self, ids: I64) -> None:
        n = self.st.delete(ids.tolist())
        if n != len(ids):
            raise RuntimeError(f"deleted {n} of {len(ids)} ids")

    def compact(self) -> None:
        self.st.compact()

    def search(self, Q: F32, k: int, batch: bool) -> Hits:
        if batch:
            rows = [h for h, _ in self.st.search_batch(Q, k=k, threads=self.threads)]
        else:
            rows = [self.st.search(q, k=k, threads=self.threads)[0] for q in Q]
        return Hits([[int(h["id"]) for h in r] for r in rows], [[h["raw_score"] for h in r] for r in rows])

    def save(self, path: Path) -> None:
        self.st.save(str(path))

    def load(self, path: Path) -> None:
        self._st = VerifiedStore.load(str(path), mmap=True, threads=self.threads, durability="manual")

    def state_hash(self) -> str | None:
        return self.st.state_hash(now_ms=0).hex()


def make(threads: int, workdir: Path) -> Uf:
    return Uf(threads)
