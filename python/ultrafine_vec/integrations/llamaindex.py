"""LlamaIndex integration for `ultrafine_vec` (`BasePydanticVectorStore`)."""

from __future__ import annotations

import asyncio
import os
from types import TracebackType
from typing import TYPE_CHECKING, Any, List, Literal, Optional, Sequence

import numpy as np
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
    VectorStoreQueryResult,
)
from llama_index.core.vector_stores.utils import (
    metadata_dict_to_node,
    node_to_metadata_dict,
)

from .._native import VerifiedStore
from ..types import Durability, Metric
from ._ids import to_record_id
from ._kwargs import reject_unknown_kwargs

if TYPE_CHECKING:
    from ..types import CompareOp, FilterDict, MembershipOp, SearchHit

DEFAULT_PERSIST_FNAME = "vector_store.json"
NAMESPACE_SEP = "__"
DEFAULT_MMR_PREFETCH_FACTOR = 4.0

_SCALAR_OPS: dict[FilterOperator, CompareOp] = {
    FilterOperator.EQ: "eq",
    FilterOperator.NE: "ne",
    FilterOperator.GT: "gt",
    FilterOperator.GTE: "gte",
    FilterOperator.LT: "lt",
    FilterOperator.LTE: "lte",
    FilterOperator.CONTAINS: "contains",
    FilterOperator.TEXT_MATCH: "contains",
}
_LIST_OPS: dict[FilterOperator, MembershipOp] = {
    FilterOperator.IN: "in",
    FilterOperator.NIN: "nin",
    FilterOperator.ANY: "any",
    FilterOperator.ALL: "all",
}


def _leaf_to_expr(f: MetadataFilter) -> FilterDict:
    op = FilterOperator(f.operator)
    value: Any = f.value
    if op in _SCALAR_OPS:
        if op == FilterOperator.TEXT_MATCH and not isinstance(value, str):
            raise ValueError("TEXT_MATCH filter value must be a string")
        return {"op": _SCALAR_OPS[op], "key": f.key, "value": value}
    if op in _LIST_OPS:
        values = value if isinstance(value, list) else [value]
        return {"op": _LIST_OPS[op], "key": f.key, "values": values}
    if op == FilterOperator.TEXT_MATCH_INSENSITIVE:
        if not isinstance(value, str):
            raise ValueError("TEXT_MATCH_INSENSITIVE filter value must be a string")
        return {"op": "icontains", "key": f.key, "value": value}
    # FilterOperator.IS_EMPTY is the only remaining operator.
    return {"op": "is_empty", "key": f.key}


def metadata_filters_to_expr(filters: Optional[MetadataFilters]) -> Optional[FilterDict]:
    """Translate LlamaIndex `MetadataFilters` (recursive) into a `FilterExpr` JSON dict."""
    if filters is None or not filters.filters:
        return None
    exprs = (
        metadata_filters_to_expr(f) if isinstance(f, MetadataFilters) else _leaf_to_expr(f)
        for f in filters.filters
    )
    children = [e for e in exprs if e is not None]
    if not children:
        return None
    condition = FilterCondition(filters.condition or FilterCondition.AND)
    if condition == FilterCondition.NOT:
        inner: FilterDict = (
            children[0] if len(children) == 1 else {"op": "or", "filters": children}
        )
        return {"op": "not", "filter": inner}
    if len(children) == 1:
        return children[0]
    return {"op": "or" if condition == FilterCondition.OR else "and", "filters": children}


class UltrafineLlamaIndexVectorStore(BasePydanticVectorStore):
    """LlamaIndex vector store backed by `ultrafine_vec.VerifiedStore`.

    Nodes are stored in full (`stores_text=True`) so `VectorStoreIndex.from_vector_store(...)`
    works without a separate docstore. `node.ref_doc_id` maps to the native `doc_id`, giving
    1:N cascade deletes and `doc_ids` query restriction. A node id that is not itself a record id
    (a decimal or a lowercase hyphenated UUID) is stored under `record_id_from_name(node_id)`.

    `aquery` runs each search on its own thread. For concurrent queries pass `threads=1`: by
    default all searches share one pool and queue in it.
    """

    stores_text: bool = True
    flat_metadata: bool = False

    collection_name: str = "llamaindex"
    metric: Metric = "cosine"
    persist_dir: Optional[str] = None
    durability: Durability = "wal"
    mmap: bool = True
    threads: Optional[int] = None

    _store: VerifiedStore = PrivateAttr()

    def __init__(
        self,
        *,
        collection_name: str = "llamaindex",
        metric: Metric = "cosine",
        dim: Optional[int] = None,
        persist_dir: Optional[str] = None,
        durability: Durability = "wal",
        mmap: bool = True,
        threads: Optional[int] = None,
        verified_store: Optional[VerifiedStore] = None,
        **kwargs: Any,
    ) -> None:
        if verified_store is not None:
            metric = verified_store.metric
        super().__init__(  # type: ignore[call-arg]  # pydantic fields
            collection_name=collection_name,
            metric=metric,
            persist_dir=None if persist_dir is None else str(persist_dir),
            durability=durability,
            mmap=mmap,
            threads=threads,
            **kwargs,
        )
        if verified_store is not None:
            self._store = verified_store
        elif persist_dir is not None:
            self._store = VerifiedStore.open_or_create(
                persist_dir,
                name=collection_name,
                dim=dim,
                metric=metric,
                durability=durability,
                mmap=mmap,
                threads=threads,
            )
        else:
            self._store = VerifiedStore.in_memory(
                name=collection_name, dim=dim, metric=metric, threads=threads
            )

    @classmethod
    def class_name(cls) -> str:
        return "UltrafineLlamaIndexVectorStore"

    @property
    def client(self) -> VerifiedStore:
        return self._store


    def add(self, nodes: Sequence[BaseNode], **add_kwargs: Any) -> List[str]:
        reject_unknown_kwargs("add", add_kwargs)
        if not nodes:
            return []
        vecs = np.ascontiguousarray([n.get_embedding() for n in nodes], dtype=np.float32)
        payloads = [
            node_to_metadata_dict(n, remove_text=False, flat_metadata=self.flat_metadata)
            for n in nodes
        ]
        ids = [n.node_id for n in nodes]
        self._store.upsert(
            vecs,
            payloads=payloads,
            ids=[to_record_id(i) for i in ids],
            doc_ids=[n.ref_doc_id for n in nodes],
        )
        return ids

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        reject_unknown_kwargs("delete", delete_kwargs)
        self._store.delete_by_doc_id(ref_doc_id)

    def delete_nodes(
        self,
        node_ids: Optional[List[str]] = None,
        filters: Optional[MetadataFilters] = None,
        **delete_kwargs: Any,
    ) -> None:
        reject_unknown_kwargs("delete_nodes", delete_kwargs)
        wanted = [to_record_id(i) for i in node_ids or ()]
        expr = metadata_filters_to_expr(filters)
        if not wanted:  # LlamaIndex convention: `[]` means "no restriction".
            if expr is not None:
                self._store.delete_by_filter(expr)
            return
        if expr is not None:
            matching = {r["id"] for r in self._store.list(filter=expr)}
            wanted = [i for i in wanted if i in matching]
        self._store.delete(wanted)

    def clear(self) -> None:
        self._store.clear()


    def get_nodes(
        self,
        node_ids: Optional[List[str]] = None,
        filters: Optional[MetadataFilters] = None,
    ) -> List[BaseNode]:
        wanted = [to_record_id(i) for i in node_ids or ()]
        expr = metadata_filters_to_expr(filters)
        if wanted and expr is None:
            recs = self._store.get_many(wanted)
        else:
            recs = self._store.list(filter=expr)
            if wanted:
                wanted_set = set(wanted)
                recs = [r for r in recs if r["id"] in wanted_set]
        return [metadata_dict_to_node(r["payload"]) for r in recs]

    def _similarity(self, hit: SearchHit) -> float:
        # Cosine / dot: raw similarity (matches `SimpleVectorStore`); L2: `1 / (1 + dist)`.
        return float(hit["score"] if self._store.metric == "l2" else hit["raw_score"])

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        if query.query_embedding is None:
            raise ValueError("UltrafineLlamaIndexVectorStore requires `query_embedding`")
        reject_unknown_kwargs(
            "query", kwargs, ("mmr_threshold", "mmr_prefetch_k", "mmr_prefetch_factor")
        )
        q = np.ascontiguousarray(query.query_embedding, dtype=np.float32).reshape(-1)
        k = query.similarity_top_k
        common: dict[str, Any] = {
            "filter": metadata_filters_to_expr(query.filters),
            # `VectorStoreIndex.from_vector_store(...).as_retriever()` passes `node_ids=[]` for
            # text-storing backends; like other LlamaIndex stores, empty means "no restriction".
            "allowed_ids": [to_record_id(i) for i in query.node_ids or ()] or None,
            "allowed_doc_ids": list(query.doc_ids) if query.doc_ids else None,
            "threads": self.threads,
        }
        mode = VectorStoreQueryMode(query.mode)
        if mode == VectorStoreQueryMode.DEFAULT:
            hits, _ = self._store.search(q, k=k, **common)
            sims = [self._similarity(h) for h in hits]
        elif mode == VectorStoreQueryMode.MMR:
            lambda_mult, fetch_k = self._mmr_params(query, kwargs)
            hits, _ = self._store.search_mmr(
                q, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult, **common
            )
            sims = [float(h["raw_score"]) for h in hits]
        else:
            raise ValueError(f"Unsupported query mode for UltrafineLlamaIndexVectorStore: {mode}")
        nodes = [metadata_dict_to_node(h["payload"] or {}) for h in hits]
        return VectorStoreQueryResult(
            nodes=nodes, similarities=sims, ids=[n.node_id for n in nodes]
        )

    @staticmethod
    def _mmr_params(query: VectorStoreQuery, kwargs: dict[str, Any]) -> tuple[float, int]:
        threshold = kwargs.get("mmr_threshold", query.mmr_threshold)
        if threshold is None:
            threshold = 0.5
        if not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
            raise ValueError("mmr_threshold must be a float between 0 and 1")
        prefetch_k = kwargs.get("mmr_prefetch_k")
        prefetch_factor = kwargs.get("mmr_prefetch_factor")
        if prefetch_k is not None and prefetch_factor is not None:
            raise ValueError("'mmr_prefetch_factor' and 'mmr_prefetch_k' are mutually exclusive")
        k = query.similarity_top_k
        if prefetch_k is None:
            factor = DEFAULT_MMR_PREFETCH_FACTOR if prefetch_factor is None else prefetch_factor
            prefetch_k = int(k * factor)
        return float(threshold), max(k, int(prefetch_k))


    def persist(self, persist_path: str, fs: Optional[Any] = None) -> None:
        """Atomically save the store as a directory at `persist_path` (local filesystem only)."""
        _require_local_fs(fs)
        self._store.save(persist_path)

    @classmethod
    def from_persist_path(
        cls,
        persist_path: str,
        fs: Optional[Any] = None,
        *,
        mmap: bool = True,
        durability: Durability = "wal",
        threads: Optional[int] = None,
    ) -> "UltrafineLlamaIndexVectorStore":
        _require_local_fs(fs)
        native = VerifiedStore.load(
            persist_path, mmap=mmap, durability=durability, threads=threads
        )
        return cls(
            collection_name=native.info()["name"],
            verified_store=native,
            persist_dir=str(persist_path),
            durability=durability,
            mmap=mmap,
            threads=threads,
        )

    @classmethod
    def from_persist_dir(
        cls,
        persist_dir: str,
        namespace: str = "default",
        fs: Optional[Any] = None,
        **kwargs: Any,
    ) -> "UltrafineLlamaIndexVectorStore":
        """Load from `<persist_dir>/<namespace>__vector_store.json/` (`StorageContext` layout)."""
        persist_path = os.path.join(
            str(persist_dir), f"{namespace}{NAMESPACE_SEP}{DEFAULT_PERSIST_FNAME}"
        )
        return cls.from_persist_path(persist_path, fs=fs, **kwargs)


    async def async_add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> List[str]:
        return await asyncio.to_thread(self.add, nodes, **kwargs)

    async def adelete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        await asyncio.to_thread(self.delete, ref_doc_id, **delete_kwargs)

    async def adelete_nodes(
        self,
        node_ids: Optional[List[str]] = None,
        filters: Optional[MetadataFilters] = None,
        **delete_kwargs: Any,
    ) -> None:
        await asyncio.to_thread(self.delete_nodes, node_ids, filters, **delete_kwargs)

    async def aget_nodes(
        self,
        node_ids: Optional[List[str]] = None,
        filters: Optional[MetadataFilters] = None,
    ) -> List[BaseNode]:
        return await asyncio.to_thread(self.get_nodes, node_ids, filters)

    async def aclear(self) -> None:
        await asyncio.to_thread(self.clear)

    async def aquery(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        return await asyncio.to_thread(self.query, query, **kwargs)

    def close(self) -> None:
        """Close the backing `VerifiedStore`, syncing its WAL and releasing its directory lock."""
        self._store.close()

    def __enter__(self) -> "UltrafineLlamaIndexVectorStore":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> Literal[False]:
        self.close()
        return False


def _require_local_fs(fs: Optional[Any]) -> None:
    if fs is None:
        return
    protocol = getattr(fs, "protocol", "file")
    protocols = (protocol,) if isinstance(protocol, str) else tuple(protocol)
    if not {"file", "local"} & set(protocols):
        raise NotImplementedError(
            "UltrafineLlamaIndexVectorStore only supports the local filesystem"
        )
