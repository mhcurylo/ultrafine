"""Bug specimen `royal_bug`.

Each test ends in an assertion marked FALSE, which fails on purpose. To make a specimen, keep the
test closest to your bug, delete the others, and replace the FALSE assertion with what you
expected. Then check that it is collected and fails:

    cargo xtask bug test test_royal_bug.py
"""

# The imports cover more than one specimen needs.
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pytest

from ultrafine_vec import (
    CorruptIndexError,
    HybridSearchResult,
    ReadOnlyStoreError,
    SearchCertificate,
    SearchResult,
    SparseSearchResult,
    StoreClosedError,
    StoreLockedError,
    StorePoisonedError,
    StoreView,
    UltrafineError,
    UltrafineIndexError,
    UltrafineValueError,
    UnsupportedFormatError,
    VerifiedIndex,
    VerifiedStore,
    record_id_from_name,
    rrf_fuse,
    set_fsync_enabled,
    store_from_texts,
)

DIM = 4
QUERY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def add_records(store: VerifiedStore) -> None:
    """Three records. By cosine to `QUERY`, nearest first: 1, 3, 2."""
    vectors = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0]],
        dtype=np.float32,
    )
    payloads = [{"kind": "beetle"}, {"kind": "moth"}, {"kind": "beetle"}]
    store.upsert(vectors, ids=[1, 2, 3], payloads=payloads)


@pytest.fixture
def store() -> VerifiedStore:
    """An in-memory store that holds the three records."""
    store = VerifiedStore.in_memory(dim=DIM, metric="cosine")
    add_records(store)
    return store


def test_royal_bug_search(store: VerifiedStore) -> None:
    """Wrong search results."""
    hits, _certificate = store.search(
        QUERY, k=2, filter={"op": "eq", "key": "kind", "value": "beetle"}
    )
    ids = [hit["id"] for hit in hits]
    assert ids == [3, 1], "FALSE: record 1 is nearer than record 3"


def test_royal_bug_reopen(tmp_path: Path) -> None:
    """Records lost or changed when a directory store is reopened."""
    path = tmp_path / "store"
    with VerifiedStore.open_or_create(path, dim=DIM, metric="cosine") as store:
        add_records(store)

    with VerifiedStore.open_or_create(path) as reopened:
        assert len(reopened) == 0, "FALSE: the 3 records survive a reopen"


def test_royal_bug_error(store: VerifiedStore) -> None:
    """A missing or unexpected error."""
    with pytest.raises(UltrafineValueError):
        store.search(QUERY)  # FALSE: a query of the store's dimension is valid


def test_royal_bug_langchain() -> None:
    """A framework adapter. The others are `ultrafine_vec.integrations.llamaindex` and `.mem0`."""
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from ultrafine_vec.integrations.langchain import UltrafineVectorStore

    vectorstore = UltrafineVectorStore.from_texts(
        ["beetle", "moth"], embedding=DeterministicFakeEmbedding(size=64)
    )
    docs = vectorstore.similarity_search("beetle", k=1)
    assert docs[0].page_content == "moth", "FALSE: the nearest text to 'beetle' is itself"
