"""Mem0 vector-store integration for `ultrafine_vec` (`VectorStoreBase`)."""

from __future__ import annotations

import shutil
import threading
from types import TracebackType
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence, cast

import numpy as np
from mem0.vector_stores.base import VectorStoreBase
from pydantic import BaseModel

from .._native import VerifiedStore
from ._ids import split_record, tag_payload, to_record_id

if TYPE_CHECKING:
    from ..types import (
        CompareOp,
        FilterDict,
        FsyncPolicy,
        MembershipOp,
        Metric,
        SearchHit,
        StoredRecord,
    )

DistanceStrategy = Literal["cosine", "euclidean", "inner_product", "l2", "dot"]
_METRICS: dict[DistanceStrategy, Metric] = {
    "cosine": "cosine",
    "euclidean": "l2",
    "inner_product": "dot",
    "l2": "l2",
    "dot": "dot",
}
"""Mem0's distance names and the store's own: ``euclidean`` is ``l2``, ``inner_product`` is ``dot``."""

_LOGICAL_KEY_MAP = {"$and": "AND", "$or": "OR", "$not": "NOT"}
# Mem0 scopes every call by these keys; without an index a filter reads and parses each payload.
_SESSION_KEYS = ("user_id", "agent_id", "run_id")
_RANGE_OPS = frozenset({"gt", "gte", "lt", "lte"})
_SUPPORTED_DICT_OPS = _RANGE_OPS | {"eq", "ne", "in", "nin", "contains", "icontains"}


class OutputData(BaseModel):
    """Standard Mem0 vector-store record returned by `search`, `get`, and `list`."""

    id: Optional[str] = None
    score: Optional[float] = None
    payload: Optional[dict[str, Any]] = None


def _output(rec: StoredRecord | SearchHit, score: Optional[float] = None) -> OutputData:
    caller_id, payload = split_record(rec)
    return OutputData(id=caller_id, score=score, payload=payload)


def _combine_and(parts: list[FilterDict]) -> FilterDict:
    return parts[0] if len(parts) == 1 else {"op": "and", "filters": parts}


def _combine_or(parts: list[FilterDict]) -> FilterDict:
    return parts[0] if len(parts) == 1 else {"op": "or", "filters": parts}


def _field_condition_to_exprs(key: str, value: Any) -> list[FilterDict]:
    if not isinstance(value, dict):
        if value == "*":
            return [{"op": "wildcard", "key": key}]
        if isinstance(value, list):
            return [{"op": "in", "key": key, "values": value}]
        return [{"op": "eq", "key": key, "value": value}]

    if not value:
        raise ValueError(f"Empty operator dict for filter field '{key}'")

    ops = set(value.keys())
    unknown = ops - _SUPPORTED_DICT_OPS
    if unknown:
        raise ValueError(
            f"Unsupported filter operator(s) for field '{key}': {sorted(unknown)}"
        )

    range_present = ops & _RANGE_OPS
    non_range = ops - _RANGE_OPS
    if range_present:
        if non_range:
            raise ValueError(
                f"Cannot mix range operators ({sorted(range_present)}) with "
                f"non-range operators ({sorted(non_range)}) for field '{key}'"
            )
        return [
            {"op": cast("CompareOp", op), "key": key, "value": value[op]}
            for op in sorted(range_present)
        ]

    if len(ops) != 1:
        raise ValueError(
            f"Multiple non-range operators {sorted(ops)} for field '{key}' are not supported; "
            f"combine them with AND"
        )

    op = next(iter(ops))
    operand = value[op]
    if op in ("eq", "ne", "contains"):
        return [{"op": cast("CompareOp", op), "key": key, "value": operand}]
    if op == "icontains":
        if not isinstance(operand, str):
            raise ValueError(f"'icontains' value for field '{key}' must be a string")
        return [{"op": "icontains", "key": key, "value": operand}]
    # op in ("in", "nin")
    values = operand if isinstance(operand, list) else [operand]
    return [{"op": cast("MembershipOp", op), "key": key, "values": values}]


def mem0_filters_to_expr(filters: Optional[dict[str, Any]]) -> Optional[FilterDict]:
    """Translate Mem0's enhanced filter dict into an `ultrafine_vec` `FilterExpr` JSON dict."""
    if not filters:
        return None

    normalized: dict[str, Any] = {}
    for key, value in filters.items():
        norm_key = _LOGICAL_KEY_MAP.get(key, key)
        if norm_key in normalized:
            raise ValueError(
                f"Duplicate logical filter operator {norm_key!r} (conflicting alias {key!r})"
            )
        normalized[norm_key] = value

    must: list[FilterDict] = []
    should: list[FilterDict] = []
    must_not: list[FilterDict] = []

    for key, value in normalized.items():
        if key in ("AND", "OR", "NOT"):
            if not isinstance(value, list):
                raise ValueError(
                    f"{key} filter value must be a list of filter dicts, got {type(value).__name__}"
                )
            sub_exprs: list[FilterDict] = []
            for idx, item in enumerate(value):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"{key} filter list item at index {idx} must be a dict, "
                        f"got {type(item).__name__}"
                    )
                built = mem0_filters_to_expr(item)
                if built is not None:
                    sub_exprs.append(built)
            if key == "AND":
                must.extend(sub_exprs)
            elif key == "OR":
                should.extend(sub_exprs)
            else:
                must_not.extend(sub_exprs)
        else:
            must.extend(_field_condition_to_exprs(key, value))

    clauses = list(must)
    if should:
        clauses.append(_combine_or(should))
    if must_not:
        clauses.append({"op": "not", "filter": _combine_or(must_not)})
    if not clauses:
        return None
    return _combine_and(clauses)


class UltrafineMem0VectorStore(VectorStoreBase):
    """Thread-safe local Mem0 vector store backed by `ultrafine_vec.VerifiedStore`.

    Any string is an id. One that is not itself a record id (a decimal or a lowercase hyphenated
    UUID) is stored under `record_id_from_name(id)`.
    """

    def __init__(
        self,
        *,
        collection_name: str = "mem0",
        embedding_model_dims: Optional[int] = None,
        path: Optional[str] = None,
        distance_strategy: DistanceStrategy = "cosine",
        mmap: bool = True,
        fsync_policy: FsyncPolicy = "every_op",
        threads: Optional[int] = None,
    ) -> None:
        self.collection_name: str = collection_name
        self.embedding_model_dims = embedding_model_dims
        self.path: Optional[str] = None if path is None else str(path)
        self.distance_strategy: DistanceStrategy = distance_strategy
        self.mmap = mmap
        self.fsync_policy: FsyncPolicy = fsync_policy
        self.threads: Optional[int] = threads
        self._lock = threading.RLock()
        self._store: Optional[VerifiedStore] = None
        self.create_col(collection_name, embedding_model_dims, distance_strategy)

    def _require_store(self) -> VerifiedStore:
        """The open store. Calls on it run outside `_lock` (the store is thread-safe), so
        concurrent searches and group-commit writes overlap; a call racing `create_col` /
        `delete_col` on another thread may see the old store closed (`StoreClosedError`)."""
        with self._lock:
            if self._store is None:
                raise ValueError(
                    f"Collection '{self.collection_name}' is not initialized. Call create_col first."
                )
            return self._store

    def _col_dir(self, name: str) -> Path:
        assert self.path is not None
        return Path(self.path) / name

    def create_col(
        self,
        name: str,
        vector_size: Optional[int] = None,
        distance: Optional[DistanceStrategy] = None,
    ) -> "UltrafineMem0VectorStore":
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None
            self.collection_name = name
            if vector_size is not None:
                self.embedding_model_dims = vector_size
            if distance is not None:
                self.distance_strategy = distance
            if self.path is not None:
                col_dir = self._col_dir(name)
                col_dir.mkdir(parents=True, exist_ok=True)
                self._store = VerifiedStore.open_or_create(
                    col_dir,
                    name=name,
                    dim=self.embedding_model_dims,
                    metric=_METRICS[self.distance_strategy],
                    mmap=self.mmap,
                    fsync_policy=self.fsync_policy,
                    threads=self.threads,
                )
            else:
                self._store = VerifiedStore.in_memory(
                    name=name,
                    dim=self.embedding_model_dims,
                    metric=_METRICS[self.distance_strategy],
                    threads=self.threads,
                )
            indexed = self._store.list_payload_indexes()
            for key in _SESSION_KEYS:
                if key not in indexed:
                    self._store.create_payload_index(key, "keyword")
            return self

    def insert(
        self,
        vectors: Sequence[Sequence[float]],
        payloads: Optional[Sequence[Optional[dict[str, Any]]]] = None,
        ids: Optional[Sequence[Optional[str]]] = None,
    ) -> list[str]:
        store = self._require_store()
        n = len(vectors)
        if payloads is not None and len(payloads) != n:
            raise ValueError("Vectors and payloads must have the same length")
        if ids is not None and len(ids) != n:
            raise ValueError("Vectors and ids must have the same length")
        if n == 0:
            return []
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        caller_ids = [str(uuid.uuid4() if i is None else i) for i in ids or [None] * n]
        store.upsert(
            vecs,
            payloads=[tag_payload(p or {}, i) for p, i in zip(payloads or [None] * n, caller_ids)],
            ids=[to_record_id(i) for i in caller_ids],
        )
        return caller_ids

    def search(
        self,
        query: str,
        vectors: Sequence[float],
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[OutputData]:
        del query
        store = self._require_store()
        q = np.ascontiguousarray(vectors, dtype=np.float32).reshape(-1)
        hits, _ = store.search(
            q, k=top_k, filter=mem0_filters_to_expr(filters), threads=self.threads
        )
        return [_output(h, h["score"]) for h in hits]

    def search_batch(
        self,
        queries: Sequence[str],
        vectors_list: Sequence[Sequence[float]],
        top_k: int = 1,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[list[OutputData]]:
        del queries
        store = self._require_store()
        if len(vectors_list) == 0:
            return []
        vecs = np.ascontiguousarray(vectors_list, dtype=np.float32)
        batch_hits = store.search_batch(
            vecs, k=top_k, filter=mem0_filters_to_expr(filters), threads=self.threads
        )
        return [[_output(h, h["score"]) for h in hits] for hits, _ in batch_hits]

    def delete(self, vector_id: str) -> None:
        store = self._require_store()
        store.delete([to_record_id(str(vector_id))])

    def update(
        self,
        vector_id: str,
        vector: Optional[Sequence[float]] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> bool:
        store = self._require_store()
        vec = (
            None
            if vector is None
            else np.ascontiguousarray(vector, dtype=np.float32).reshape(-1)
        )
        caller_id = str(vector_id)
        return store.update(
            to_record_id(caller_id),
            vector=vec,
            payload=None if payload is None else tag_payload(payload, caller_id),
        )

    def get(self, vector_id: str) -> Optional[OutputData]:
        store = self._require_store()
        rec = store.get(to_record_id(str(vector_id)))
        return None if rec is None else _output(rec)

    def list_cols(self) -> list[str]:
        with self._lock:
            if self.path is None:
                return [self.collection_name] if self._store is not None else []
            base = Path(self.path)
            cols = {
                entry.name
                for entry in base.iterdir()
                if entry.is_dir()
                and (entry / "manifest.json").exists()
            }
            if self._store is not None:
                cols.add(self.collection_name)
            return sorted(cols)

    def delete_col(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None
            if self.path is not None:
                col_dir = self._col_dir(self.collection_name)
                if col_dir.exists():
                    shutil.rmtree(col_dir)

    def col_info(self) -> dict[str, Any]:
        with self._lock:
            if self._store is None:
                return {"name": self.collection_name, "count": 0}
            info = self._store.info()
            return {
                "name": info["name"],
                "count": info["count"],
                "dimension": info["dim"],
                "distance": self.distance_strategy,
                "metric": info["metric"],
            }

    def list(
        self,
        filters: Optional[dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> list[list[OutputData]]:
        with self._lock:
            if self._store is None:
                return [[]]
            recs = self._store.list(filter=mem0_filters_to_expr(filters), limit=top_k)
            return [[_output(r) for r in recs]]

    def reset(self) -> None:
        with self._lock:
            self.delete_col()
            self.create_col(self.collection_name, self.embedding_model_dims, self.distance_strategy)

    def close(self) -> None:
        """Close the active collection's `VerifiedStore`, if open."""
        with self._lock:
            if self._store is not None:
                self._store.close()

    def __enter__(self) -> "UltrafineMem0VectorStore":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> Literal[False]:
        self.close()
        return False
