"""LangChain integrations for `ultrafine_vec`."""

from __future__ import annotations

import math
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Sequence, cast
import uuid

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from .._native import VerifiedStore
from ._ids import split_record, tag_payload, to_record_id
from ._kwargs import reject_unknown_kwargs

if TYPE_CHECKING:
    from ..types import Durability, FilterDict, Metric, RecordId, SearchHit, StoredRecord

_CONTENT_KEY = "__ultrafine_page_content__"


def _record_to_document(rec: StoredRecord | SearchHit) -> Document:
    caller_id, payload = split_record(rec)
    page_content = str(payload.pop(_CONTENT_KEY, ""))
    return Document(id=caller_id, page_content=page_content, metadata=payload)


def _translate_lc_filter(
    filt: Any,
) -> tuple[FilterDict | None, Callable[[dict[str, Any]], bool] | None]:
    if filt is None:
        return None, None
    if callable(filt):
        return None, filt
    if isinstance(filt, dict):
        if "op" in filt:
            return cast("FilterDict", filt), None
        clauses: list[FilterDict] = []
        for k, v in filt.items():
            if isinstance(v, list):
                clauses.append({"op": "in", "key": k, "values": v})
            else:
                clauses.append({"op": "eq", "key": k, "value": v})
        if not clauses:
            return None, None
        if len(clauses) == 1:
            return clauses[0], None
        return {"op": "and", "filters": clauses}, None
    raise ValueError(f"Unsupported filter type: {type(filt).__name__}")


class UltrafineVectorStore(VectorStore):
    """LangChain `VectorStore` backed by `ultrafine_vec.VerifiedStore`.

    Any string is a document id. One that is not itself a record id (a decimal or a lowercase
    hyphenated UUID) is stored under `record_id_from_name(id)`; that is the id `client` shows.
    """

    def __init__(
        self,
        embedding: Embeddings,
        *,
        metric: Metric = "cosine",
        persist_directory: str | Path | None = None,
        durability: Durability = "wal",
        mmap: bool = True,
        dim: int | None = None,
        threads: int | None = None,
        _store: VerifiedStore | None = None,
    ) -> None:
        self._embedding = embedding
        self._threads = threads
        if _store is not None:
            self._store = _store
        elif persist_directory is not None:
            self._store = VerifiedStore.open_or_create(
                persist_directory,
                name="langchain",
                dim=dim,
                metric=metric,
                durability=durability,
                mmap=mmap,
                threads=threads,
            )
        else:
            self._store = VerifiedStore.in_memory(
                name="langchain", dim=dim, metric=metric, threads=threads
            )

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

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

        for doc in documents:
            if _CONTENT_KEY in doc.metadata:
                raise ValueError(f"{_CONTENT_KEY!r} is a reserved metadata key")

        texts = [doc.page_content for doc in documents]
        vecs = np.ascontiguousarray(
            self._embedding.embed_documents(texts), dtype=np.float32
        )
        payloads = [
            tag_payload({**doc.metadata, _CONTENT_KEY: doc.page_content}, doc_id)
            for doc, doc_id in zip(documents, resolved_ids)
        ]
        self._store.upsert(
            vecs, payloads=payloads, ids=[to_record_id(i) for i in resolved_ids]
        )
        return resolved_ids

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
        self._store.delete([to_record_id(str(i)) for i in ids])
        return True

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        recs = self._store.get_many([to_record_id(str(i)) for i in ids])
        return [_record_to_document(r) for r in recs]

    def _resolve_filter(
        self, filter: Any
    ) -> tuple[FilterDict | None, list[RecordId] | None, bool]:
        expr, pred = _translate_lc_filter(filter)
        if pred is None:
            return expr, None, False
        allowed = [
            rec["id"]
            for rec in self._store.list()
            if pred(_record_to_document(rec).metadata)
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
        expr, allowed_ids, empty_pred = self._resolve_filter(filter)
        if empty_pred:
            return []
        q = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        hits, _ = self._store.search(
            q,
            k=k,
            filter=expr,
            allowed_ids=allowed_ids,
            score_threshold=kwargs.get("score_threshold"),
            threshold_on_raw=True,
            threads=self._threads,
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
        expr, allowed_ids, empty_pred = self._resolve_filter(filter)
        if empty_pred:
            return []
        q = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        hits, _ = self._store.search_mmr(
            q,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=expr,
            allowed_ids=allowed_ids,
            threads=self._threads,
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
        self._store.save(dir_path)

    @classmethod
    def load(
        cls,
        dir_path: str | Path,
        embedding: Embeddings,
        *,
        mmap: bool = True,
        durability: Durability = "wal",
        threads: int | None = None,
    ) -> "UltrafineVectorStore":
        native = VerifiedStore.load(dir_path, mmap=mmap, durability=durability, threads=threads)
        return cls(embedding=embedding, threads=threads, _store=native)

    def close(self) -> None:
        """Close the backing `VerifiedStore`, syncing its WAL and releasing its directory lock."""
        self._store.close()

    def __enter__(self) -> "UltrafineVectorStore":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> Literal[False]:
        self.close()
        return False
