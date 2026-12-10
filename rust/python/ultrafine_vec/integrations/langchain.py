"""LangChain integrations for `ultrafine_vec`."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict


class UltrafineRetriever(BaseRetriever):
    """Certified 100%-exact Top-k LangChain `BaseRetriever` over `UltrafineRAGStore`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: Any
    k: int = 4
    ordered: bool = True
    parallel: bool = True
    filter_fn: Callable[[dict[str, Any]], bool] | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        k: int | None = None,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[Document]:
        eff_k = self.k if k is None else k
        eff_filter = self.filter_fn if filter_fn is None else filter_fn
        docs, cert = self.store.retrieve(
            query,
            k=eff_k,
            ordered=self.ordered,
            parallel=self.parallel,
            filter_fn=eff_filter,
        )
        return [
            Document(
                id=str(d.doc_index),
                page_content=d.text,
                metadata={
                    **d.metadata,
                    "doc_index": d.doc_index,
                    "score": d.score,
                    "ultrafine_cert": repr(cert),
                },
            )
            for d in docs
        ]
