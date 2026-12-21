"""Pure comparators over top-k id lists. No engine imports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

Ids = Sequence[Sequence[int]]
Scored = Sequence[tuple[int, float]]


def _check(a: Ids, b: Ids, k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(a) != len(b):
        raise ValueError(f"query counts differ: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("no queries")
    for row in (*a, *b):
        if len(row) != k or len(set(row)) != k:
            raise ValueError(f"every result must hold exactly k={k} distinct ids, got {list(row)}")


def self_set(a: Ids, b: Ids, k: int) -> float:
    """Mean over queries of |R_A ∩ R_B| / k."""
    _check(a, b, k)
    return sum(len(set(x) & set(y)) for x, y in zip(a, b, strict=True)) / (k * len(a))


def self_ord(a: Ids, b: Ids, k: int) -> float:
    """Fraction of queries with R_A == R_B as sequences."""
    _check(a, b, k)
    return sum(list(x) == list(y) for x, y in zip(a, b, strict=True)) / len(a)


def merge_topk(shards: Sequence[Scored], k: int) -> list[int]:
    """Top-k ids over the union of per-shard `(id, score)` lists, by (score desc, id asc).
    Shard id sets must be disjoint and hold at least `k` hits in total."""
    pool = [p for s in shards for p in s]
    if len({i for i, _ in pool}) != len(pool):
        raise ValueError("shards share an id")
    if len(pool) < k:
        raise ValueError(f"shards hold {len(pool)} hits < k={k}")
    pool.sort(key=lambda p: (-p[1], p[0]))
    return [i for i, _ in pool[:k]]


@dataclass(frozen=True)
class Cell:
    """One (engine, perturbation) result. `na` carries the reason when the cell does not apply."""

    engine: str
    perturbation: str
    set_k: float | None = None
    ord_k: float | None = None
    state_hash_eq: bool | None = None
    na: str | None = None


def grade(engine: str, perturbation: str, a: Ids, b: Ids, k: int, state_hash_eq: bool | None = None) -> Cell:
    return Cell(engine, perturbation, self_set(a, b, k), self_ord(a, b, k), state_hash_eq)


def not_applicable(engine: str, perturbation: str, reason: str) -> Cell:
    return Cell(engine, perturbation, na=reason)
