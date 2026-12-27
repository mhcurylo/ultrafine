"""Fill a `VerifiedStore` from texts and an embedding function."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._native import UltrafineValueError, VerifiedStore
from .types import RecordIdLike


def store_from_texts(
    texts: Sequence[str],
    embed: Callable[[list[str]], ArrayLike],
    /,
    *,
    metadatas: Sequence[Mapping[str, object]] | None = None,
    ids: Sequence[RecordIdLike] | None = None,
    store: VerifiedStore | None = None,
    text_key: str = "text",
    batch_size: int = 1024,
) -> VerifiedStore:
    """Embed `texts` in chunks of `batch_size` and upsert them into `store`.

    `embed` maps a list of texts to a `(len, dim)` array, which is converted to `float32`. Each
    record's payload is its metadata plus `{text_key: text}`. `store` defaults to a new in-memory
    cosine store; pass a `VerifiedStore` for another metric or persistence. Returns the store;
    query it with `store.search(query_vector, ...)` or `store.search_batch(query_vectors, ...)`.

    Raises `UltrafineValueError` if `metadatas` or `ids` differ in length from `texts`, a metadata
    mapping already has `text_key`, `batch_size < 1`, or `embed` returns a row count other than
    its input's length. Errors from `upsert` propagate; chunks upserted before them stay.
    """
    n = len(texts)
    if batch_size < 1:
        raise UltrafineValueError(f"batch_size must be >= 1, got {batch_size}")
    if metadatas is not None and len(metadatas) != n:
        raise UltrafineValueError(f"metadatas length ({len(metadatas)}) != texts length ({n})")
    if ids is not None and len(ids) != n:
        raise UltrafineValueError(f"ids length ({len(ids)}) != texts length ({n})")
    metas: Sequence[Mapping[str, object]] = metadatas if metadatas is not None else [{}] * n
    payloads: list[dict[str, object]] = []
    for i, (text, meta) in enumerate(zip(texts, metas)):
        if text_key in meta:
            raise UltrafineValueError(f"metadatas[{i}] already has the text key {text_key!r}")
        payloads.append({**meta, text_key: text})

    out = store if store is not None else VerifiedStore(name="texts")
    for lo in range(0, n, batch_size):
        chunk = list(texts[lo : lo + batch_size])
        vecs = np.ascontiguousarray(embed(chunk), dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(chunk):
            raise UltrafineValueError(
                f"embed returned shape {vecs.shape} for {len(chunk)} texts; expected (len, dim)"
            )
        out.upsert(
            vecs,
            payloads=payloads[lo : lo + batch_size],
            ids=None if ids is None else ids[lo : lo + batch_size],
        )
    return out
