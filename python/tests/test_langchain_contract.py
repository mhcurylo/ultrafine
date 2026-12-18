"""Contract and component tests for the LangChain `VectorStore` adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Generator
import warnings

import numpy as np
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_tests.integration_tests.vectorstores import VectorStoreIntegrationTests

from ultrafine_vec.integrations.langchain import UltrafineVectorStore


class TestUltrafineVectorStoreStandard(VectorStoreIntegrationTests):
    """Official upstream LangChain `VectorStoreIntegrationTests` (24/24 sync + async, zero overrides)."""

    @pytest.fixture
    def vectorstore(self) -> Generator[UltrafineVectorStore, None, None]:
        store = UltrafineVectorStore(embedding=self.get_embeddings())
        try:
            yield store
        finally:
            store.delete(None)


def test_as_retriever_filters_and_empty_match() -> None:
    emb = DeterministicFakeEmbedding(size=64)
    texts = [f"doc {i}" for i in range(6)]
    metas = [{"tenant": "beta" if i % 2 else "alpha"} for i in range(6)]
    vs = UltrafineVectorStore.from_texts(texts, embedding=emb, metadatas=metas)

    by_dict = vs.as_retriever(search_kwargs={"k": 3, "filter": {"tenant": "beta"}})
    docs = by_dict.invoke("doc 1")
    assert len(docs) == 3
    assert all(d.metadata["tenant"] == "beta" for d in docs)

    by_fn = vs.as_retriever(search_kwargs={"k": 3, "filter": lambda m: m["tenant"] == "alpha"})
    assert all(d.metadata["tenant"] == "alpha" for d in by_fn.invoke("doc 0"))
    assert vs.as_retriever(search_kwargs={"k": 3, "filter": {"tenant": "none"}}).invoke("x") == []

    hits, cert = vs.client.search(np.asarray(emb.embed_query("doc 2"), dtype=np.float32), k=1)
    assert len(hits) == 1 and cert.total_docs == 6


def test_vectorstore_metrics_mmr_filter_retriever_and_persist(tmp_path: Path) -> None:
    emb = DeterministicFakeEmbedding(size=384)
    texts = [
        "Alpha clinical vaccine trial",
        "Beta genomic sequencing study",
        "Gamma protein folding paper",
        "Delta clinical oncology trial",
    ]
    metas = [
        {"tenant": "alpha", "tags": ["clinical", "biomed"]},
        {"tenant": "beta", "tags": ["genetics"]},
        {"tenant": "gamma", "tags": ["biomed"]},
        {"tenant": "alpha", "tags": ["clinical"]},
    ]

    for metric in ("cosine", "l2", "dot"):
        vs = UltrafineVectorStore.from_texts(
            texts,
            embedding=emb,
            metadatas=metas,
            ids=["d0", "d1", "d2", "d3"],
            metric=metric,
        )
        assert vs.embeddings is emb

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rel = vs.similarity_search_with_relevance_scores("Alpha clinical vaccine trial", k=3)
            assert len(rel) == 3
            assert all(0.0 <= sc <= 1.0 for _, sc in rel)
            assert not any("Relevance scores must be between" in str(w.message) for w in caught)
        if metric != "cosine":
            # MMR mixes relevance and redundancy, both cosine: Dot / L2 stores refuse it.
            with pytest.raises(ValueError, match="cosine store"):
                vs.max_marginal_relevance_search("Alpha clinical vaccine trial", k=2, fetch_k=4)

    vs = UltrafineVectorStore.from_documents(
        [
            Document(id="d0", page_content=texts[0], metadata=metas[0]),
            Document(id="d1", page_content=texts[1], metadata=metas[1]),
            Document(id="d2", page_content=texts[2], metadata=metas[2]),
            Document(id="d3", page_content=texts[3], metadata=metas[3]),
        ],
        embedding=emb,
        persist_directory=str(tmp_path / "lc_store"),
        auto_persist=True,
    )

    f_dict = vs.similarity_search("trial", k=4, filter={"tenant": "alpha"})
    assert len(f_dict) == 2 and all(d.metadata["tenant"] == "alpha" for d in f_dict)
    f_list = vs.similarity_search("trial", k=4, filter={"tenant": ["beta", "gamma"]})
    assert len(f_list) == 2
    f_expr = vs.similarity_search(
        "trial", k=4, filter={"op": "contains", "key": "tags", "value": "clinical"}
    )
    assert len(f_expr) == 2
    f_call = vs.similarity_search("trial", k=4, filter=lambda m: m["tenant"] == "beta")
    assert len(f_call) == 1 and f_call[0].id == "d1"
    assert vs.add_documents([]) == []
    assert len(vs.similarity_search("trial", k=2, filter={})) == 2
    assert vs.similarity_search("trial", k=4, filter=lambda _m: False) == []
    assert vs.max_marginal_relevance_search("trial", k=2, filter=lambda _m: False) == []

    q_vec = emb.embed_query("Alpha clinical vaccine trial")
    by_vec = vs.similarity_search_by_vector(q_vec, k=2)
    assert len(by_vec) == 2 and by_vec[0].id == "d0"

    mmr_docs = vs.max_marginal_relevance_search("Alpha clinical vaccine trial", k=2, fetch_k=4, lambda_mult=0.5)
    assert len(mmr_docs) == 2
    mmr_vec = vs.max_marginal_relevance_search_by_vector(q_vec, k=2, fetch_k=4, lambda_mult=0.5)
    assert mmr_vec == mmr_docs

    for st in ("similarity", "mmr", "similarity_score_threshold"):
        kwargs = {"k": 2} if st != "similarity_score_threshold" else {"k": 2, "score_threshold": 0.0}
        r = vs.as_retriever(search_type=st, search_kwargs=kwargs)
        out = r.invoke("Alpha clinical vaccine trial")
        assert len(out) >= 1

    save_dir = tmp_path / "manual_save"
    vs.save(save_dir)
    loaded = UltrafineVectorStore.load(save_dir, embedding=emb, mmap=True)
    assert loaded.get_by_ids(["d0"])[0].page_content == texts[0]

    with pytest.raises(ValueError):
        vs.add_documents([Document(page_content="x")], ids=["a", "b"])
    with pytest.raises(ValueError):
        vs.add_texts(["x"], metadatas=[{}, {}])
    with pytest.raises(ValueError):
        vs.add_texts(["x"], ids=["a", "b"])
    with pytest.raises(ValueError):
        vs.similarity_search("x", filter=12345)


@pytest.mark.real_embed
def test_vectorstore_and_retriever_with_real_fastembed() -> None:
    from langchain_community.embeddings import FastEmbedEmbeddings

    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    texts = [
        "mRNA vaccines elicit strong neutralizing antibody responses against viral spike proteins.",
        "CRISPR-Cas9 gene editing enables targeted double-strand DNA cleavage.",
        "Statins reduce LDL cholesterol synthesis by inhibiting HMG-CoA reductase.",
        "Deep ocean hydrothermal vents support chemosynthetic archaeal ecosystems.",
    ]
    metas = [{"topic": "bio"}, {"topic": "bio"}, {"topic": "cardio"}, {"topic": "geo"}]

    vs = UltrafineVectorStore.from_texts(texts, embedding=emb, metadatas=metas)
    res = vs.similarity_search("How do statins lower cholesterol?", k=2)
    assert len(res) == 2
    assert "HMG-CoA reductase" in res[0].page_content

    ret_res = vs.as_retriever(search_kwargs={"k": 2}).invoke("How do statins lower cholesterol?")
    assert "HMG-CoA reductase" in ret_res[0].page_content


def test_unsupported_kwargs_raise() -> None:
    emb = DeterministicFakeEmbedding(size=8)
    vs = UltrafineVectorStore(embedding=emb)
    vs.add_texts(["a", "b"], ids=["1", "2"])
    q = emb.embed_query("a")
    calls: list[Callable[[], object]] = [
        lambda: vs.add_texts(["c"], batch_size=4),
        lambda: vs.add_documents([Document(page_content="c")], batch_size=4),
        lambda: vs.delete(["1"], cascade=True),
        lambda: vs.similarity_search_with_score_by_vector(q, k=1, ef=64),
        lambda: vs.max_marginal_relevance_search_by_vector(q, k=1, ef=64),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="does not support"):
            call()
    assert len(vs.similarity_search_with_score_by_vector(q, k=2)) == 2


class _CountingEmbedding(DeterministicFakeEmbedding):
    """Records every `embed_query` input; raises `ValueError` on the text "boom"."""

    seen: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.seen.append(text)
        if text == "boom":
            raise ValueError("boom")
        return super().embed_query(text)


class _StartCounter(BaseCallbackHandler):
    def __init__(self, on_start: Callable[[], object] | None = None) -> None:
        self.starts = 0
        self.on_start = on_start

    def on_retriever_start(self, serialized: dict[str, Any], query: str, **kwargs: Any) -> None:
        self.starts += 1
        if self.on_start is not None:
            self.on_start()


def _counting_store() -> tuple[UltrafineVectorStore, _CountingEmbedding]:
    emb = _CountingEmbedding(size=32, seen=[])
    texts = [f"doc {i}" for i in range(12)]
    metas = [{"tenant": "beta" if i % 2 else "alpha"} for i in range(12)]
    return UltrafineVectorStore.from_texts(texts, embedding=emb, metadatas=metas), emb


QUERIES_WITH_DUP = ["doc 1", "doc 1", "doc 2", "doc 7"]


async def test_retriever_batch_runs_one_search_batch() -> None:
    vs, emb = _counting_store()
    ret = vs.as_retriever(search_kwargs={"k": 3, "filter": {"tenant": "beta"}})
    expected = [ret.invoke(q) for q in QUERIES_WITH_DUP]

    emb.seen.clear()
    counter = _StartCounter()
    assert ret.batch(QUERIES_WITH_DUP, config={"callbacks": [counter]}) == expected
    assert sorted(emb.seen) == ["doc 1", "doc 2", "doc 7"]
    assert counter.starts == len(QUERIES_WITH_DUP)

    emb.seen.clear()
    assert await ret.abatch(QUERIES_WITH_DUP) == expected
    assert sorted(emb.seen) == ["doc 1", "doc 2", "doc 7"]
    assert all(d.metadata["tenant"] == "beta" for docs in expected for d in docs)


async def test_retriever_batch_falls_back_to_one_search_per_query() -> None:
    vs, emb = _counting_store()
    fallbacks: list[tuple[VectorStoreRetriever, dict[str, Any]]] = [
        (vs.as_retriever(search_type="mmr", search_kwargs={"k": 2}), {}),
        (vs.as_retriever(search_kwargs={"k": 2, "score_threshold": -1.0}), {}),
        (vs.as_retriever(search_kwargs={"k": 2, "filter": lambda m: m["tenant"] == "alpha"}), {}),
        (vs.as_retriever(search_kwargs={"k": 2}), {"k": 1}),
    ]
    for ret, kwargs in fallbacks:
        expected = [ret.invoke(q, **kwargs) for q in QUERIES_WITH_DUP]
        emb.seen.clear()
        assert ret.batch(QUERIES_WITH_DUP, **kwargs) == expected
        assert len(emb.seen) == len(QUERIES_WITH_DUP)
        emb.seen.clear()
        assert await ret.abatch(QUERIES_WITH_DUP, **kwargs) == expected
        assert len(emb.seen) == len(QUERIES_WITH_DUP)
    assert len(fallbacks[3][0].batch(["doc 1", "doc 2"], k=1)[0]) == 1

    single = vs.as_retriever(search_kwargs={"k": 2})
    assert single.batch(["doc 3"]) == [single.invoke("doc 3")]

    out = single.batch(["doc 3", "boom"], return_exceptions=True)
    assert out[0] == single.invoke("doc 3")
    assert isinstance(out[1], ValueError)


def test_retriever_prefetch_is_private_to_its_retriever() -> None:
    vs, _ = _counting_store()
    other = vs.as_retriever(search_kwargs={"k": 1})
    nested: list[list[Document]] = []
    counter = _StartCounter(on_start=lambda: nested.append(other.invoke("doc 4")) if not nested else None)
    ret = vs.as_retriever(search_kwargs={"k": 3})
    ret.batch(["doc 4", "doc 5"], config={"callbacks": [counter]})
    assert nested[0] == other.invoke("doc 4")
    assert len(nested[0]) == 1
