"""LangChain integrations for `ultrafine_vec`."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence, cast
import uuid

import numpy as np
from langchain_core.documents import Document
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import get_executor_for_config
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever

from .._native import VerifiedStore
from ._kwargs import reject_unknown_kwargs

if TYPE_CHECKING:
    from .._native import SearchHit, StoredRecord

_CONTENT_KEY = "__ultrafine_page_content__"

# The retriever whose `batch` / `abatch` is running and its `search_batch` results by query
# text. LangChain copies the context into each worker thread and task, so only the invokes of
# that call see it.
_PREFETCHED: ContextVar[tuple[object, dict[str, list[Document]]] | None] = ContextVar(
    "ultrafine_prefetched", default=None
)


def _record_to_document(rec: StoredRecord | SearchHit) -> Document:
    payload = dict(rec.get("payload") or {})
    page_content = str(payload.pop(_CONTENT_KEY, ""))
    return Document(id=rec["id"], page_content=page_content, metadata=payload)


def _translate_lc_filter(
    filt: Any,
) -> tuple[str | None, Callable[[dict[str, Any]], bool] | None]:
    if filt is None:
        return None, None
    if callable(filt):
        return None, filt
    if isinstance(filt, dict):
        if "op" in filt:
            return json.dumps(filt), None
        clauses = []
        for k, v in filt.items():
            if isinstance(v, list):
                clauses.append({"op": "in", "key": k, "values": v})
            else:
                clauses.append({"op": "eq", "key": k, "value": v})
        if not clauses:
            return None, None
        expr = clauses[0] if len(clauses) == 1 else {"op": "and", "filters": clauses}
        return json.dumps(expr), None
    raise ValueError(f"Unsupported filter type: {type(filt).__name__}")


class UltrafineVectorStore(VectorStore):
    """LangChain `VectorStore` backed by `ultrafine_vec.VerifiedStore`."""

    def __init__(
        self,
        embedding: Embeddings,
        *,
        metric: str = "cosine",
        persist_directory: str | Path | None = None,
        auto_persist: bool = False,
        use_mmap: bool = False,
        dim: int | None = None,
        _store: VerifiedStore | None = None,
    ) -> None:
        self._embedding = embedding
        if _store is not None:
            self._store = _store
        elif persist_directory is not None:
            self._store = VerifiedStore.open_or_create(
                "langchain",
                str(persist_directory),
                dim=dim,
                metric=metric,
                auto_persist=auto_persist,
                use_mmap=use_mmap,
            )
        else:
            self._store = VerifiedStore(
                name="langchain",
                dim=dim,
                metric=metric,
                persist_dir=None,
                auto_persist=False,
                use_mmap=use_mmap,
            )

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    def as_retriever(self, **kwargs: Any) -> VectorStoreRetriever:
        """`VectorStoreRetriever` whose `batch` / `abatch` run one `VerifiedStore.search_batch`.

        Applies to `search_type="similarity"` with `search_kwargs` limited to `k` and a dict
        filter; every other case runs one search per query. Results equal `invoke` per query.
        """
        tags = kwargs.pop("tags", None) or [*self._get_retriever_tags()]
        return _SearchBatchRetriever(vectorstore=self, tags=tags, **kwargs)

    @property
    def client(self) -> VerifiedStore:
        """The backing `VerifiedStore`; its `search` also returns the `SearchCertificate`."""
        return self._store

    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        reject_unknown_kwargs("add_documents", kwargs, ("ids",))
        if not documents:
            return []
        explicit_ids = kwargs.get("ids")
        if explicit_ids is not None:
            if len(explicit_ids) != len(documents):
                raise ValueError(
                    f"ids length ({len(explicit_ids)}) != documents length ({len(documents)})"
                )
            resolved_ids = [
                str(eid)
                if eid is not None
                else (str(doc.id) if doc.id is not None else str(uuid.uuid4()))
                for doc, eid in zip(documents, explicit_ids)
            ]
        else:
            resolved_ids = [
                str(doc.id) if doc.id is not None else str(uuid.uuid4())
                for doc in documents
            ]

        texts = [doc.page_content for doc in documents]
        vecs = np.ascontiguousarray(
            self._embedding.embed_documents(texts), dtype=np.float32
        )
        payloads = [{**doc.metadata, _CONTENT_KEY: doc.page_content} for doc in documents]
        return self._store.upsert(vecs, payloads=payloads, ids=resolved_ids)

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        reject_unknown_kwargs("add_texts", kwargs)
        texts_list = list(texts)
        if metadatas is not None and len(metadatas) != len(texts_list):
            raise ValueError(
                f"metadatas length ({len(metadatas)}) != texts length ({len(texts_list)})"
            )
        if ids is not None and len(ids) != len(texts_list):
            raise ValueError(f"ids length ({len(ids)}) != texts length ({len(texts_list)})")
        docs = [
            Document(
                id=ids[i] if ids is not None else None,
                page_content=t,
                metadata=dict(metadatas[i]) if metadatas is not None else {},
            )
            for i, t in enumerate(texts_list)
        ]
        return self.add_documents(docs, ids=ids)

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool:
        reject_unknown_kwargs("delete", kwargs)
        if ids is None:
            self._store.clear()
            return True
        self._store.delete([str(i) for i in ids])
        return True

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        recs = self._store.get_many([str(i) for i in ids])
        return [_record_to_document(r) for r in recs]

    def _resolve_filter(
        self, filter: Any
    ) -> tuple[str | None, list[str] | None, bool]:
        filter_json, pred = _translate_lc_filter(filter)
        if pred is None:
            return filter_json, None, False
        allowed = [
            rec["id"]
            for rec in self._store.list()
            if pred({k: v for k, v in rec["payload"].items() if k != _CONTENT_KEY})
        ]
        return None, allowed, len(allowed) == 0

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        metric = self._store.metric
        if metric == "cosine":
            return lambda s: max(0.0, min(1.0, (1.0 + s) * 0.5))
        if metric == "l2":
            return lambda d: 1.0 / (1.0 + max(0.0, d))
        return lambda s: 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, s))))

    def similarity_search_with_score_by_vector(
        self,
        embedding: Sequence[float],
        k: int = 4,
        filter: Any = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        reject_unknown_kwargs("similarity_search", kwargs, ("score_threshold",))
        filter_json, allowed_ids, empty_pred = self._resolve_filter(filter)
        if empty_pred:
            return []
        q = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        hits, _ = self._store.search(
            q,
            k=k,
            filter_json=filter_json,
            allowed_ids=allowed_ids,
            score_threshold=kwargs.get("score_threshold"),
            threshold_on_raw=True,
        )
        return [(_record_to_document(h), float(h["raw_score"])) for h in hits]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Any = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        q_emb = self._embedding.embed_query(query)
        return self.similarity_search_with_score_by_vector(
            q_emb, k=k, filter=filter, **kwargs
        )

    def similarity_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        filter: Any = None,
        **kwargs: Any,
    ) -> list[Document]:
        return [
            doc
            for doc, _ in self.similarity_search_with_score_by_vector(
                embedding, k=k, filter=filter, **kwargs
            )
        ]

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Any = None,
        **kwargs: Any,
    ) -> list[Document]:
        return [
            doc
            for doc, _ in self.similarity_search_with_score(
                query, k=k, filter=filter, **kwargs
            )
        ]

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: Any = None,
        **kwargs: Any,
    ) -> list[Document]:
        reject_unknown_kwargs("max_marginal_relevance_search", kwargs)
        filter_json, allowed_ids, empty_pred = self._resolve_filter(filter)
        if empty_pred:
            return []
        q = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        hits, _ = self._store.search_mmr(
            q,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter_json=filter_json,
            allowed_ids=allowed_ids,
        )
        return [_record_to_document(h) for h in hits]

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: Any = None,
        **kwargs: Any,
    ) -> list[Document]:
        q_emb = self._embedding.embed_query(query)
        return self.max_marginal_relevance_search_by_vector(
            q_emb,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=filter,
            **kwargs,
        )

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> "UltrafineVectorStore":
        store = cls(embedding=embedding, **kwargs)
        store.add_texts(texts, metadatas=metadatas, ids=ids)
        return store

    def save(self, dir_path: str | Path) -> None:
        self._store.save(str(dir_path))

    @classmethod
    def load(
        cls,
        dir_path: str | Path,
        embedding: Embeddings,
        *,
        mmap: bool = True,
        auto_persist: bool = False,
    ) -> "UltrafineVectorStore":
        native = VerifiedStore.load(str(dir_path), mmap=mmap, auto_persist=auto_persist)
        return cls(embedding=embedding, _store=native)


class _SearchBatchRetriever(VectorStoreRetriever):
    """`VectorStoreRetriever` over `UltrafineVectorStore` with a batched `batch` / `abatch`.

    The batch embeds each distinct query with `embed_query` (in LangChain's executor) and runs
    one `search_batch`; LangChain's per-input `invoke` (callbacks, `return_exceptions`) then
    returns the prefetched documents.
    """

    def _prefetch(
        self, inputs: list[str], config: RunnableConfig | list[RunnableConfig] | None
    ) -> dict[str, list[Document]] | None:
        if self.search_type != "similarity" or len(inputs) < 2:
            return None
        if set(self.search_kwargs) - {"k", "filter"}:
            return None
        vs = cast(UltrafineVectorStore, self.vectorstore)
        filter_json, allowed_ids, _ = vs._resolve_filter(self.search_kwargs.get("filter"))
        if allowed_ids is not None:
            return None
        queries = list(dict.fromkeys(inputs))
        try:
            with get_executor_for_config(config[0] if isinstance(config, list) else config) as ex:
                vecs = list(ex.map(vs.embeddings.embed_query, queries))
            rows = vs.client.search_batch(
                np.asarray(vecs, dtype=np.float32),
                k=self.search_kwargs.get("k", 4),
                filter_json=filter_json,
            )
        except Exception:
            # The per-query path raises the same error for each input, under LangChain's
            # `return_exceptions` and callback handling.
            return None
        return {q: [_record_to_document(h) for h in hits] for q, (hits, _) in zip(queries, rows)}

    def _take(self, query: str) -> list[Document] | None:
        pre = _PREFETCHED.get()
        if pre is None or pre[0] is not self:
            return None
        return [doc.model_copy() for doc in pre[1][query]]

    def batch(
        self,
        inputs: list[str],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[list[Document]]:
        pre = None if kwargs else self._prefetch(inputs, config)
        token = _PREFETCHED.set(None if pre is None else (self, pre))
        try:
            return super().batch(inputs, config, return_exceptions=return_exceptions, **kwargs)
        finally:
            _PREFETCHED.reset(token)

    async def abatch(
        self,
        inputs: list[str],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any | None,
    ) -> list[list[Document]]:
        pre = None
        if not kwargs:
            pre = await asyncio.get_running_loop().run_in_executor(
                None, self._prefetch, inputs, config
            )
        token = _PREFETCHED.set(None if pre is None else (self, pre))
        try:
            return await super().abatch(
                inputs, config, return_exceptions=return_exceptions, **kwargs
            )
        finally:
            _PREFETCHED.reset(token)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> list[Document]:
        docs = self._take(query)
        if docs is not None:
            return docs
        return super()._get_relevant_documents(query, run_manager=run_manager, **kwargs)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun, **kwargs: Any
    ) -> list[Document]:
        docs = self._take(query)
        if docs is not None:
            return docs
        return await super()._aget_relevant_documents(
            query, run_manager=run_manager, **kwargs
        )
