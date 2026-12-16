"""LlamaIndex integration for `ultrafine_vec` (`BasePydanticVectorStore`)."""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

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
from ._kwargs import reject_unknown_kwargs

if TYPE_CHECKING:
    from .._native import SearchHit

DEFAULT_PERSIST_FNAME = "vector_store.json"
NAMESPACE_SEP = "__"
DEFAULT_MMR_PREFETCH_FACTOR = 4.0

_SCALAR_OPS = {
    FilterOperator.EQ: "eq",
    FilterOperator.NE: "ne",
    FilterOperator.GT: "gt",
    FilterOperator.GTE: "gte",
    FilterOperator.LT: "lt",
    FilterOperator.LTE: "lte",
    FilterOperator.CONTAINS: "contains",
    FilterOperator.TEXT_MATCH: "contains",
}
_LIST_OPS = {
    FilterOperator.IN: "in",
    FilterOperator.NIN: "nin",
    FilterOperator.ANY: "any",
    FilterOperator.ALL: "all",
}


def _leaf_to_expr(f: MetadataFilter) -> dict[str, Any]:
    op = FilterOperator(f.operator)
    if op in _SCALAR_OPS:
        if op == FilterOperator.TEXT_MATCH and not isinstance(f.value, str):
            raise ValueError("TEXT_MATCH filter value must be a string")
        return {"op": _SCALAR_OPS[op], "key": f.key, "value": f.value}
    if op in _LIST_OPS:
        values = f.value if isinstance(f.value, list) else [f.value]
        return {"op": _LIST_OPS[op], "key": f.key, "values": values}
    if op == FilterOperator.TEXT_MATCH_INSENSITIVE:
        if not isinstance(f.value, str):
            raise ValueError("TEXT_MATCH_INSENSITIVE filter value must be a string")
        return {"op": "icontains", "key": f.key, "value": f.value}
    # FilterOperator.IS_EMPTY is the only remaining operator.
    return {"op": "is_empty", "key": f.key}


def metadata_filters_to_expr(filters: Optional[MetadataFilters]) -> Optional[dict[str, Any]]:
    """Translate LlamaIndex `MetadataFilters` (recursive) into a `FilterExpr` JSON dict."""
    if filters is None or not filters.filters:
        return None
    children = [
        metadata_filters_to_expr(f) if isinstance(f, MetadataFilters) else _leaf_to_expr(f)
        for f in filters.filters
    ]
    children = [c for c in children if c is not None]
    if not children:
        return None
    condition = FilterCondition(filters.condition or FilterCondition.AND)
    if condition == FilterCondition.NOT:
        inner = children[0] if len(children) == 1 else {"op": "or", "filters": children}
        return {"op": "not", "filter": inner}
    if len(children) == 1:
        return children[0]
    return {"op": condition.value, "filters": children}


def _filter_json(filters: Optional[MetadataFilters]) -> Optional[str]:
    expr = metadata_filters_to_expr(filters)
    return None if expr is None else json.dumps(expr)


class UltrafineLlamaIndexVectorStore(BasePydanticVectorStore):
    """Certified exact Top-k LlamaIndex vector store backed by `ultrafine_vec.VerifiedStore`.

    Nodes are stored in full (`stores_text=True`) so `VectorStoreIndex.from_vector_store(...)`
    works without a separate docstore. `node.ref_doc_id` maps to the native `doc_id`, giving
    1:N cascade deletes and `doc_ids` query restriction.
    """

    stores_text: bool = True
    flat_metadata: bool = False

    collection_name: str = "llamaindex"
    metric: str = "cosine"
    persist_dir: Optional[str] = None
    auto_persist: bool = False
    use_mmap: bool = False

    _store: VerifiedStore = PrivateAttr()

    def __init__(
        self,
        *,
        collection_name: str = "llamaindex",
        metric: str = "cosine",
        dim: Optional[int] = None,
        persist_dir: Optional[str] = None,
        auto_persist: bool = False,
        use_mmap: bool = False,
        verified_store: Optional[VerifiedStore] = None,
        **kwargs: Any,
    ) -> None:
        if verified_store is not None:
            metric = verified_store.metric
        super().__init__(  # type: ignore[call-arg]  # pydantic fields
            collection_name=collection_name,
            metric=metric,
            persist_dir=None if persist_dir is None else str(persist_dir),
            auto_persist=auto_persist,
            use_mmap=use_mmap,
            **kwargs,
        )
        if verified_store is not None:
            self._store = verified_store
        elif persist_dir is not None:
            self._store = VerifiedStore.open_or_create(
                collection_name,
                str(persist_dir),
                dim=dim,
                metric=metric,
                auto_persist=auto_persist,
                use_mmap=use_mmap,
            )
        else:
            self._store = VerifiedStore(
                name=collection_name, dim=dim, metric=metric, use_mmap=use_mmap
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
        doc_ids = [n.ref_doc_id for n in nodes]
        return self._store.upsert(vecs, payloads=payloads, ids=ids, doc_ids=doc_ids)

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
        node_ids = node_ids or None  # LlamaIndex convention: `[]` means "no restriction".
        filter_json = _filter_json(filters)
        if node_ids is None and filter_json is None:
            return
        if filter_json is None:
            assert node_ids is not None
            self._store.delete(list(node_ids))
            return
        if node_ids is None:
            self._store.delete_by_filter(filter_json)
            return
        wanted = set(node_ids)
        matching = [r["id"] for r in self._store.list(filter_json=filter_json) if r["id"] in wanted]
        self._store.delete(matching)

    def clear(self) -> None:
        self._store.clear()


    def get_nodes(
        self,
        node_ids: Optional[List[str]] = None,
        filters: Optional[MetadataFilters] = None,
    ) -> List[BaseNode]:
        node_ids = node_ids or None
        filter_json = _filter_json(filters)
        if node_ids is not None and filter_json is None:
            recs = self._store.get_many(list(node_ids))
        else:
            recs = self._store.list(filter_json=filter_json)
            if node_ids is not None:
                wanted = set(node_ids)
                recs = [r for r in recs if r["id"] in wanted]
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
            "filter_json": _filter_json(query.filters),
            # `VectorStoreIndex.from_vector_store(...).as_retriever()` passes `node_ids=[]` for
            # text-storing backends; like other LlamaIndex stores, empty means "no restriction".
            "allowed_ids": list(query.node_ids) if query.node_ids else None,
            "allowed_doc_ids": list(query.doc_ids) if query.doc_ids else None,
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
        return VectorStoreQueryResult(
            nodes=[metadata_dict_to_node(h["payload"]) for h in hits],
            similarities=sims,
            ids=[h["id"] for h in hits],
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
        self._store.save(str(persist_path))

    @classmethod
    def from_persist_path(
        cls,
        persist_path: str,
        fs: Optional[Any] = None,
        *,
        mmap: bool = True,
        auto_persist: bool = False,
    ) -> "UltrafineLlamaIndexVectorStore":
        _require_local_fs(fs)
        native = VerifiedStore.load(str(persist_path), mmap=mmap, auto_persist=auto_persist)
        return cls(
            collection_name=native.info()["name"],
            verified_store=native,
            persist_dir=str(persist_path),
            auto_persist=auto_persist,
            use_mmap=mmap,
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


def _require_local_fs(fs: Optional[Any]) -> None:
    if fs is None:
        return
    protocol = getattr(fs, "protocol", "file")
    protocols = (protocol,) if isinstance(protocol, str) else tuple(protocol)
    if not {"file", "local"} & set(protocols):
        raise NotImplementedError(
            "UltrafineLlamaIndexVectorStore only supports the local filesystem"
        )
