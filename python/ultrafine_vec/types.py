"""Types of the arguments and results of `ultrafine_vec`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NewType, SupportsIndex, TypedDict, Union
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "CheckStatus",
    "CompareFilter",
    "CompareOp",
    "Durability",
    "FileCheck",
    "FilterDict",
    "FilterLike",
    "FloatArray",
    "FsyncPolicy",
    "FusedHit",
    "GroupFilter",
    "HybridHit",
    "JsonInput",
    "JsonValue",
    "KeyFilter",
    "ListCursor",
    "ListPage",
    "ListPageWithVectors",
    "MatrixLike",
    "MembershipFilter",
    "MembershipOp",
    "Metric",
    "NotFilter",
    "PayloadIndexKind",
    "RecordId",
    "RecordIdLike",
    "ScrubCursor",
    "ScrubIssue",
    "ScrubProgress",
    "SearchHit",
    "SearchTimings",
    "SparseHit",
    "SparseInput",
    "SparseRow",
    "SparseStats",
    "StoreInfo",
    "StoreStats",
    "StoredRecord",
    "SubstringFilter",
    "VectorLike",
    "VerifyReport",
]

RecordId = Union[int, UUID]
"""A record id as the store returns it: an ``int`` below ``2**64``, otherwise a ``uuid.UUID``.

Both are one 128-bit value, so the nil UUID is the id ``0`` and comes back as ``0``."""

RecordIdLike = Union[SupportsIndex, UUID, str]
"""A record id argument: an integer in ``0..2**64``, a ``uuid.UUID``, or the text of either
(decimal, or hyphenated in any letter case). ``bool`` is a ``TypeError``. Any other string is an
``UltrafineValueError``; map names to ids with ``record_id_from_name``."""

FloatArray = Union[NDArray[np.float32], NDArray[np.float64]]
"""A ``float32`` or ``float64`` array. Any other dtype, integers and ``float16`` included, is a
``TypeError``: convert with ``astype``."""

VectorLike = Union[FloatArray, Sequence[float]]
"""One vector: a contiguous 1-D float array or a sequence of floats."""

MatrixLike = Union[FloatArray, Sequence[VectorLike]]
"""One vector per row: a C-contiguous 2-D float array or a sequence of equal-length vectors."""

JsonValue = Union[None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]]
"""A payload value as the store returns it."""

JsonInput = Union[None, bool, int, float, str, Sequence["JsonInput"], Mapping[str, "JsonInput"]]
"""A value in a filter: any sequence is read as a list and any mapping as a dict. Floats must be
finite. ``bytes``, ``bytearray`` and ``memoryview`` are a ``TypeError``, though
type checkers take them for sequences of ``int``."""

Metric = Literal["cosine", "dot", "l2"]
FsyncPolicy = Literal["every_op", "group_commit", "batched", "none"]
Durability = Literal["wal", "manual"]
"""``wal``: every write is logged (synced per ``fsync_policy``) before it returns. ``manual``:
writes reach the directory only through ``checkpoint()`` or ``save()``; a crash or ``close()``
loses the rest. A payload of 4 GiB or more is refused by those calls, not by the write; the error
names its record."""
PayloadIndexKind = Literal["keyword", "integer", "float", "bool", "datetime"]
CheckStatus = Literal["ok", "corrupt", "missing", "unchecked"]

CompareOp = Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains"]
MembershipOp = Literal["in", "nin", "any", "all"]


class CompareFilter(TypedDict):
    """The field `key` compared with one value."""

    op: CompareOp
    key: str
    value: JsonInput


class MembershipFilter(TypedDict):
    """The field `key`, or its elements if it is a list, compared with several values."""

    op: MembershipOp
    key: str
    values: Sequence[JsonInput]


class SubstringFilter(TypedDict):
    """The text of the field `key` contains `value`, ignoring case."""

    op: Literal["icontains"]
    key: str
    value: str


class KeyFilter(TypedDict):
    """``is_empty``: the field `key` is missing, null or empty. ``wildcard``: always true."""

    op: Literal["is_empty", "wildcard"]
    key: str


class GroupFilter(TypedDict):
    """Every one (``and``) or at least one (``or``) of `filters` matches."""

    op: Literal["and", "or"]
    filters: Sequence[FilterDict]


class NotFilter(TypedDict):
    """`filter` does not match."""

    op: Literal["not"]
    filter: FilterDict


FilterDict = Union[
    CompareFilter, MembershipFilter, SubstringFilter, KeyFilter, GroupFilter, NotFilter
]
"""A filter expression, such as ``{"op": "eq", "key": "tenant", "value": "acme"}``. An unknown or
missing key raises ``UltrafineValueError``. Annotate a filter built outside the call:
``f: FilterDict = {...}``."""

FilterLike = Union[FilterDict, str]
"""A filter argument: a ``FilterDict`` or the same as a JSON string."""

SparseInput = tuple[Sequence[int], Sequence[float]]
"""``(indices, weights)``: float weights are quantized with the store's ``sparse_scale``
(``round_half_even(w * scale)``); without one they must be integers in ``0..=65535``."""

SparseRow = tuple[list[int], list[int]]
"""A stored sparse part: strictly increasing term ids and their nonzero integer weights."""

ListCursor = NewType("ListCursor", tuple[int, int])
"""Opaque ``(layout_epoch, slot)`` resume point returned by ``VerifiedStore.list_page``: a plain
tuple at run time. Wrap one read back from storage: ``ListCursor((epoch, slot))``."""

ScrubCursor = NewType("ScrubCursor", tuple[int, int, int, int])
"""Opaque ``(main gen_id, chunk id or 0 for Main, file, block)`` resume point returned by
``VerifiedStore.scrub``: a plain tuple at run time, like ``ListCursor``."""


class StoredRecord(TypedDict):
    """A record without its vector."""

    id: RecordId
    doc_id: str | None
    payload: dict[str, JsonValue]


class SearchHit(TypedDict):
    """One hit of a dense search."""

    id: RecordId
    doc_id: str | None
    score: float
    """Higher is better: cosine and L2 in ``[0, 1]``, dot the inner product. Rounded down from the
    exact value: ``score_threshold=t`` keeps the hit exactly when ``score >= t``."""
    raw_score: float
    """Cosine in ``[-1, 1]``, inner product or L2 distance. Cosine and dot are rounded down, the
    distance up: with ``threshold_on_raw``, ``score_threshold=t`` keeps the hit exactly when
    ``raw_score >= t``, on L2 stores when ``raw_score <= t``."""
    payload: dict[str, JsonValue] | None
    """``None`` when the search ran with ``with_payload=False``."""


class SearchTimings(TypedDict):
    """Wall time of each pass of ``VerifiedIndex.search_timed``, in nanoseconds."""

    prepare_ns: int
    """Query quantization."""
    scan_ns: int
    """INT8 scan of the codes."""
    refine_ns: int
    """Tighter bounds for the documents the scan left undecided."""
    exact_ns: int
    """Exact INT16 reads."""
    total_ns: int
    """The whole call."""


class SparseHit(TypedDict):
    """One hit of ``VerifiedStore.search_sparse``."""

    id: RecordId
    doc_id: str | None
    score: int
    """Exact integer ``sum(q_j * w_j)`` (always > 0)."""
    payload: dict[str, JsonValue] | None
    """``None`` when the search ran with ``with_payload=False``."""


class SparseStats(TypedDict):
    """Posting statistics of one sparse search."""

    postings_scored: int
    ties_beyond_k: int


class HybridHit(TypedDict):
    """One hit of ``VerifiedStore.search_hybrid``."""

    id: RecordId
    doc_id: str | None
    score: float
    """``w_dense * dense_score + w_sparse * sparse_score``: the exact key converted to a float
    with at most two roundings, not clamped. With weights 1 and 0 it can differ from ``dense_score`` in the last bits."""
    dense_score: float
    """Exact INT16-ref cosine, as ``raw_score`` of ``search``."""
    sparse_score: int
    """Exact integer ``sum(q_j * w_j)`` (``0`` without a shared term)."""
    payload: dict[str, JsonValue] | None
    """``None`` when the search ran with ``with_payload=False``."""


class FusedHit(TypedDict):
    """One id of ``rrf_fuse``."""

    id: RecordId
    num: int
    den: int
    """The exact fused score is ``num / den`` (reduced); order and ties use the fraction."""
    score: float
    """``num / den`` as a float, for display only."""
    ranks: list[int | None]
    """1-based rank in each input list, ``None`` where absent."""


class ListPage(TypedDict):
    """One page of ``VerifiedStore.list_page`` without vectors."""

    records: list[StoredRecord]
    codes: None
    norms_q20: None
    sparse: None
    next: ListCursor | None
    """Cursor for the next page; ``None`` once exhausted (a filtered last page can be empty)."""


class ListPageWithVectors(TypedDict):
    """One page of ``VerifiedStore.list_page(with_vectors=True)``."""

    records: list[StoredRecord]
    codes: NDArray[np.int16]
    """``(n, dim)`` exact unit INT16 codes, row-aligned with ``records``."""
    norms_q20: NDArray[np.uint64]
    """``(n,)`` L2 norms in Q20.20 fixed point (``round(‖x‖ · 2**20)``, ``>= 1`` for a nonzero
    vector); ``codes / S_REF * (norms_q20 / 2**20)[:, None]`` reconstructs the vectors."""
    sparse: list[SparseRow | None]
    """Each record's stored sparse part; feed back to ``upsert_exact``."""
    next: ListCursor | None
    """Cursor for the next page; ``None`` once exhausted (a filtered last page can be empty)."""


class StoreInfo(TypedDict):
    """Result of ``VerifiedStore.info``."""

    name: str
    count: int
    dim: int | None
    metric: Metric
    tombstones: int
    is_mmap: bool


class StoreStats(TypedDict):
    """Result of ``VerifiedStore.stats``."""

    name: str
    count: int
    total_slots: int
    tombstones: int
    tombstone_ratio: float
    dim: int | None
    metric: Metric
    gen_id: int
    last_seq: int
    wal_bytes: int
    wal_ops: int
    is_mmap: bool
    is_payload_disk_backed: bool
    quantized_ram_bytes: int
    exact_store_bytes: int
    payload_disk_bytes: int
    indexed_fields: dict[str, PayloadIndexKind]
    total_queries: int
    total_candidates_scanned: int
    total_exact_reads: int
    total_pruned: int
    overall_pruning_ratio: float
    ttl_records: int
    expired_unpurged: int
    maintenance_error: str | None
    """Compactions, checkpoints and folds that failed without harming the store, until one of
    the same kind (or a compaction) succeeds, or for a fold a full checkpoint. The write that made one due succeeded; later
    writes try again, at growing intervals."""


class FileCheck(TypedDict):
    """One check of a ``VerifyReport``."""

    file: str
    """Path relative to the store directory, e.g. ``gen_000002/payloads.bin``."""
    status: CheckStatus
    """``"unchecked"``: another damaged file prevents the check."""
    detail: str


class VerifyReport(TypedDict):
    """Result of ``VerifiedStore.verify`` and ``verify_dir``."""

    ok: bool
    """``True`` when no check is ``"corrupt"`` or ``"missing"``."""
    format_version: int | None
    gen_id: int | None
    payload_frames_checked: int
    blocks_checked: int
    """64 KiB blocks re-hashed against the generation's ``checksums.bin``."""
    wal_frames: int
    wal_torn_tail: bool
    """The WAL ends in a torn write, cut off on the next writable open. Damage to synced writes
    makes the WAL's check ``"corrupt"`` instead, if anything was written after that sync."""
    checks: list[FileCheck]


class ScrubIssue(TypedDict):
    """Damage found by ``VerifiedStore.scrub``."""

    file: str
    block: int | None
    """Damaged 64 KiB block, or ``None`` when the whole file is unreadable or resized."""
    detail: str


class ScrubProgress(TypedDict):
    """Result of one ``VerifiedStore.scrub`` step."""

    gen_id: int
    restarted: bool
    """The cursor came from an older Main generation, so this step started over."""
    blocks_checked: int
    bytes_checked: int
    issues: list[ScrubIssue]
    next: ScrubCursor | None
    """Pass back as ``cursor``; ``None`` once Main and every delta chunk are scrubbed."""
