"""PDX `IndexPDXIVF` (F32, cosine, seed 42), searched with `nprobe = 0` (every cluster). ADSampling
prunes dimensions, so a scan of every cluster is not exact. `build` assigns row ids `0..n-1` in
input order; `add` re-appends under the row id the deleted id held. Scores are negated cosine
distances. `save` writes live rows only, so `compact` is a save / load round trip."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pdxearch
from pdxearch import IndexPDXIVF

from . import F32, I64, Hits, NotApplicable

SEED = 42


class Pdx:
    name = "PDX IVF-F32 nprobe=ALL"

    def __init__(self, threads: int, workdir: Path) -> None:
        self.threads, self.workdir = threads, workdir
        self.raw: Any = None
        self.row2id: dict[int, int] = {}
        self.id2row: dict[int, int] = {}

    def build(self, D: F32, ids: I64) -> None:
        ix = IndexPDXIVF(num_dimensions=D.shape[1], distance_metric="cosine", normalize=True, seed=SEED,
                         n_threads=self.threads)
        ix.build(D)
        self.raw = ix._index
        self.row2id = {r: int(i) for r, i in enumerate(ids)}
        self.id2row = {i: r for r, i in self.row2id.items()}

    def add(self, D: F32, ids: I64) -> None:
        for v, i in zip(D, ids, strict=True):
            r = self.id2row[int(i)]
            self.raw.append(r, np.ascontiguousarray(v, dtype=np.float32))
            self.row2id[r] = int(i)

    def delete(self, ids: I64) -> None:
        for i in ids:
            r = self.id2row[int(i)]
            if not self.raw.delete(r):
                raise RuntimeError(f"PDX delete({r}) for id {int(i)} returned False")
            del self.row2id[r]

    def compact(self) -> None:
        p = self.workdir / f"compact{len(list(self.workdir.iterdir()))}"
        self.save(p)
        self.load(p)

    def search(self, Q: F32, k: int, batch: bool) -> Hits:
        if batch:
            raise NotApplicable("pdxearch IndexPDXIVF.search() takes one 1-D query; no native batch call")
        self.raw.set_nprobe(0)
        out = Hits()
        for q in Q:
            rows, dist = self.raw.search(np.ascontiguousarray(q, dtype=np.float32), k)
            out.ids.append([self.row2id[int(r)] for r in rows])
            out.scores.append([-float(d) for d in dist])
        return out

    def save(self, path: Path) -> None:
        path.mkdir()
        self.raw.save(str(path / "index.pdx"))
        (path / "rows.json").write_text(json.dumps(sorted(self.row2id.items())))

    def load(self, path: Path) -> None:
        self.raw = pdxearch.load_index(str(path / "index.pdx"))
        self.row2id = {int(r): int(i) for r, i in json.loads((path / "rows.json").read_text())}
        self.id2row |= {i: r for r, i in self.row2id.items()}

    def state_hash(self) -> str | None:
        return None


def make(threads: int, workdir: Path) -> Pdx:
    return Pdx(threads, workdir)
