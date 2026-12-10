"""Drop-in RAG store over `VerifiedIndex`."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ._native import SearchCertificate, VerifiedIndex


@dataclass
class RetrievedDocument:
    """Single retrieved document with its index, score, and metadata."""

    doc_index: int
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        nrm = float(np.linalg.norm(arr))
        return arr if nrm == 0.0 else (arr / nrm).astype(np.float32)
    nrms = np.linalg.norm(arr, axis=1, keepdims=True)
    nrms = np.where(nrms == 0.0, 1.0, nrms)
    return np.ascontiguousarray(arr / nrms, dtype=np.float32)


class UltrafineRAGStore:
    """Drop-in certified exact Top-k RAG store backed by INT8-in-RAM + mmap exact fallback."""

    def __init__(
        self,
        texts: Sequence[str],
        index: VerifiedIndex,
        embed_query: Callable[[str], np.ndarray],
        metadatas: Sequence[dict[str, Any]] | None = None,
        normalize: bool = True,
    ) -> None:
        if len(texts) != len(index):
            raise ValueError(f"texts length ({len(texts)}) != index length ({len(index)})")
        self.texts = list(texts)
        self.metadatas = (
            [dict(m) for m in metadatas]
            if metadatas is not None
            else [{} for _ in range(len(texts))]
        )
        self.index = index
        self.embed_query = embed_query
        self.normalize = normalize

    @classmethod
    def from_texts(
        cls,
        texts: Sequence[str],
        embed_docs: Callable[[Sequence[str]], np.ndarray],
        embed_query: Callable[[str], np.ndarray],
        metadatas: Sequence[dict[str, Any]] | None = None,
        mmap_path: str | Path | None = None,
        normalize: bool = True,
    ) -> "UltrafineRAGStore":
        emb = np.ascontiguousarray(embed_docs(texts), dtype=np.float32)
        if normalize:
            emb = _l2_normalize(emb)
        mp = str(mmap_path) if mmap_path is not None else None
        index = VerifiedIndex.from_numpy(emb, mmap_path=mp)
        return cls(
            texts=texts,
            index=index,
            embed_query=embed_query,
            metadatas=metadatas,
            normalize=normalize,
        )

    def save(self, dir_path: str | Path) -> None:
        """Persist index (`index.ufv`, `exact_i16.bin`) and document metadata (`store_meta.json`)."""
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.index.save(str(out_dir))
        meta_payload = {
            "texts": self.texts,
            "metadatas": self.metadatas,
            "normalize": self.normalize,
        }
        (out_dir / "store_meta.json").write_text(
            json.dumps(meta_payload), encoding="utf-8"
        )

    @classmethod
    def load(
        cls,
        dir_path: str | Path,
        embed_query: Callable[[str], np.ndarray],
        mmap: bool = True,
    ) -> "UltrafineRAGStore":
        """Load a persisted `UltrafineRAGStore` from `dir_path`."""
        in_dir = Path(dir_path)
        meta = json.loads((in_dir / "store_meta.json").read_text(encoding="utf-8"))
        index = VerifiedIndex.load(str(in_dir), mmap=mmap)
        return cls(
            texts=meta["texts"],
            index=index,
            embed_query=embed_query,
            metadatas=meta["metadatas"],
            normalize=bool(meta.get("normalize", True)),
        )

    def retrieve(
        self,
        query: str,
        k: int = 10,
        ordered: bool = False,
        parallel: bool = True,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[list[RetrievedDocument], SearchCertificate]:
        q_emb = np.ascontiguousarray(self.embed_query(query), dtype=np.float32).reshape(-1)
        if self.normalize:
            q_emb = _l2_normalize(q_emb)
        if filter_fn is not None:
            allowed_ids = np.fromiter(
                (i for i, m in enumerate(self.metadatas) if filter_fn(m)),
                dtype=np.int64,
            )
            idxs, scores, cert = self.index.search_filtered(
                q_emb, allowed_ids, k=k, ordered=ordered, parallel=parallel
            )
        else:
            idxs, scores, cert = self.index.search(q_emb, k=k, ordered=ordered, parallel=parallel)
        docs = [
            RetrievedDocument(
                doc_index=int(idx),
                text=self.texts[int(idx)],
                score=float(sc),
                metadata=self.metadatas[int(idx)],
            )
            for idx, sc in zip(idxs.tolist(), scores.tolist())
        ]
        return docs, cert

    def as_langchain_retriever(
        self,
        k: int = 10,
        ordered: bool = True,
        parallel: bool = True,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> Any:
        """Return a real LangChain `BaseRetriever` (`UltrafineRetriever`)."""
        from .integrations.langchain import UltrafineRetriever

        return UltrafineRetriever(
            store=self,
            k=k,
            ordered=ordered,
            parallel=parallel,
            filter_fn=filter_fn,
        )
