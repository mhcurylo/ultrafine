"""Payload columns in numpy that turn a `Filter` into row numbers: what a caller of a library
without payload filters has to write. FAISS documents only ID selectors; its baseline in the
NeurIPS'23 filter track likewise keeps its own metadata lists and scans the matching rows."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from typing import Any

import numpy as np

from .types import I64, Cond, Filter, Payload

Ranges = list[tuple[int, int]]

# Above this share of the rows, testing whole columns is cheaper than sorting the listed rows.
BROAD = 1 / 16


class _Column:
    """`codes[row]` is the rank of the row's value among the distinct `values`; the rows with code
    `c` are `order[starts[c]:starts[c + 1]]`, ascending."""

    def __init__(self, raw: Sequence[Any]) -> None:
        distinct, codes = np.unique(np.asarray(raw), return_inverse=True)
        self.values: list[Any] = distinct.tolist()
        self.code = {v: c for c, v in enumerate(self.values)}
        self.codes = codes.astype(np.int32)
        self.order: I64 = np.argsort(self.codes, kind="stable").astype(np.int64)
        self.starts: list[int] = [0, *np.cumsum(np.bincount(self.codes)).tolist()]

    def ranges(self, c: Cond) -> Ranges:
        """The half-open code ranges that satisfy `c`."""
        if c.op in ("eq", "in"):
            wanted = c.value if isinstance(c.value, tuple) else (c.value,)
            return [(self.code[v], self.code[v] + 1) for v in wanted if v in self.code]
        cut = bisect_left(self.values, c.value)
        return [(0, cut)] if c.op == "lt" else [(cut, len(self.values))]

    def count(self, rs: Ranges) -> int:
        return sum(self.starts[hi] - self.starts[lo] for lo, hi in rs)

    def rows(self, rs: Ranges) -> I64:
        parts = [self.order[self.starts[lo] : self.starts[hi]] for lo, hi in rs]
        if len(rs) == 1 and rs[0][1] - rs[0][0] == 1:
            return parts[0]
        return np.sort(np.concatenate(parts)) if parts else np.empty(0, np.int64)

    def test(self, rs: Ranges, rows: I64 | None) -> Any:
        """Whether each of `rows` (every row if None) lies in one of `rs`."""
        codes = self.codes if rows is None else self.codes[rows]
        ok = np.zeros(len(codes), dtype=bool)
        for lo, hi in rs:
            ok |= codes == lo if hi - lo == 1 else (codes >= lo) & (codes < hi)
        return ok


class Columns:
    def __init__(self, payloads: Sequence[Payload]) -> None:
        self._payloads = payloads
        self._columns: dict[str, _Column] = {}

    def prepare(self, flt: Filter) -> None:
        """Build the columns `flt` reads. `rows` needs them."""
        for c in (*flt.must, *flt.any_of):
            key = c.numeric().key
            if key not in self._columns:
                self._columns[key] = _Column([p[key] for p in self._payloads])

    def rows(self, flt: Filter) -> I64:
        """The ascending rows that satisfy `flt`, from the smallest condition's rows, or from whole
        columns when that condition keeps more than `BROAD` of them."""
        must = [(self._columns[c.key], self._columns[c.key].ranges(c)) for c in map(Cond.numeric, flt.must)]
        either = [(self._columns[c.key], self._columns[c.key].ranges(c)) for c in map(Cond.numeric, flt.any_of)]
        must.sort(key=lambda m: m[0].count(m[1]))
        rows: I64 | None = None
        if must and must[0][0].count(must[0][1]) <= BROAD * len(self._payloads):
            rows = must[0][0].rows(must[0][1])
            must = must[1:]
        tests = [col.test(rs, rows) for col, rs in must]
        if either:
            tests.append(np.logical_or.reduce([col.test(rs, rows) for col, rs in either]))
        if not tests:
            assert rows is not None, "a filter without conditions"
            return rows
        ok = np.logical_and.reduce(tests)
        return np.flatnonzero(ok).astype(np.int64) if rows is None else rows[ok]
