"""Type stubs for the compiled PyO3 extension ``ultrafine_vec._native``."""

from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Literal, NamedTuple, TypedDict, Union

JsonValue = Union[None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]]

class UltrafineError(Exception):
    """Base class of every error raised by ultrafine-vec (``except UltrafineError``).

    Raised directly for internal errors: a panic in the native core is caught at the
    FFI boundary and re-raised as ``UltrafineError("internal error (caught panic): ...")``.
    """

class UltrafineValueError(UltrafineError, builtins.ValueError):
    """Invalid dimension, vector, parameter, mask, filter or argument."""

class UltrafineIndexError(UltrafineError, builtins.IndexError):
    """A document id is out of range."""

class StoreLockedError(UltrafineError, builtins.BlockingIOError):
    """The store directory is locked by another writer."""

class StoreClosedError(UltrafineError, builtins.ValueError):
    """A mutation was attempted on a closed store."""

class StorePoisonedError(UltrafineError, builtins.OSError):
    """An earlier WAL write, sync or checkpoint failed: memory may be ahead of the disk, so the
    handle refuses reads and writes. Close and reopen the store."""

class ReadOnlyStoreError(UltrafineError, builtins.PermissionError):
    """A mutation was attempted on a store opened with ``open_readonly``."""

class CorruptIndexError(UltrafineError, builtins.OSError):
    """Index or WAL data on disk is corrupt or unsupported (not merely missing)."""

# I/O failures are raised as plain ``OSError`` (with ``errno`` set when available).

import numpy as np
from numpy.typing import ArrayLike, NDArray

BLOCK_SIZE: int
"""Quantization block size (number of dimensions per INT8 block)."""

S_REF: int
"""Scale of the INT16 reference quantization."""

Metric = Literal["cosine", "dot", "l2"]
"""Canonical metric names. Aliases ``ip``/``inner_product`` (dot) and ``euclidean`` (l2) are also accepted at runtime."""

FsyncPolicy = Literal["every_op", "group_commit", "batched", "none"]
Durability = Literal["wal", "manual"]
"""``wal``: every write is logged (synced per ``fsync_policy``) before it returns. ``manual``:
writes reach the directory only through ``checkpoint()`` or ``save()``; a crash or ``close()``
loses the rest."""
PayloadIndexKind = Literal["keyword", "integer", "float", "bool", "datetime"]
FilterLike = Union[Mapping[str, object], str]
"""A filter expression: a mapping such as ``{"op": "eq", "key": "tenant", "value": "acme"}``
(nested through ``and`` / ``or`` / ``not``), or the same as a JSON string."""

class StoredRecord(TypedDict):
    id: str
    doc_id: str | None
    payload: dict[str, JsonValue]

class SearchHit(TypedDict):
    id: str
    doc_id: str | None
    score: float
    raw_score: float
    payload: dict[str, JsonValue]

class StoreInfo(TypedDict):
    name: str
    count: int
    dim: int | None
    metric: Metric
    tombstones: int
    is_mmap: bool

class StoreStats(TypedDict):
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
    indexed_fields: dict[str, str]
    total_queries: int
    total_candidates_scanned: int
    total_exact_reads: int
    total_pruned: int
    overall_pruning_ratio: float
    ttl_records: int
    expired_unpurged: int

CheckStatus = Literal["ok", "corrupt", "missing", "unchecked"]

class FileCheck(TypedDict):
    file: str
    """Path relative to the store directory, e.g. ``gen_000002/payloads.bin``."""
    status: CheckStatus
    detail: str

class VerifyReport(TypedDict):
    ok: bool
    """``True`` when no check is ``"corrupt"`` or ``"missing"``."""
    format_version: int | None
    gen_id: int | None
    payload_frames_checked: int
    blocks_checked: int
    """64 KiB blocks re-hashed against the generation's ``checksums.bin``."""
    wal_frames: int
    wal_torn_tail: bool
    checks: list[FileCheck]

ListCursor = tuple[int, int]
"""Opaque ``(layout_epoch, slot)`` resume point returned by ``list_page``."""

SparseInput = tuple[Sequence[int], Sequence[float]]
"""``(indices, weights)``: float weights are quantized with the store's ``sparse_scale``
(``round_half_even(w * scale)``); without one they must be integers in ``0..=65535``."""

SparseRow = tuple[list[int], list[int]]
"""A stored sparse part: strictly increasing term ids and their nonzero integer weights."""

class SparseHit(TypedDict):
    id: str
    doc_id: str | None
    score: int
    """Exact integer ``sum(q_j * w_j)`` (always > 0)."""
    payload: dict[str, JsonValue]

class SparseStats(TypedDict):
    postings_scored: int
    ties_beyond_k: int

class HybridHit(TypedDict):
    id: str
    doc_id: str | None
    score: float
    """``w_dense * dense_score + w_sparse * sparse_score`` (a rounding of the exact key)."""
    dense_score: float
    """Exact INT16-ref cosine, as ``search`` returns it."""
    sparse_score: int
    """Exact integer ``sum(q_j * w_j)`` (``0`` without a shared term)."""
    payload: dict[str, JsonValue]

class ListPage(TypedDict):
    records: list[StoredRecord]
    codes: NDArray[np.int16] | None
    """``(n, dim)`` exact unit INT16 codes (``with_vectors=True``), row-aligned with ``records``."""
    norms_q20: NDArray[np.uint64] | None
    """``(n,)`` L2 norms in Q20.20 fixed point (``round(‖x‖ · 2**20)``, ``>= 1`` for a nonzero
    vector); ``codes / S_REF * (norms_q20 / 2**20)[:, None]`` reconstructs the vectors."""
    sparse: list[SparseRow | None] | None
    """Each record's stored sparse part (``with_vectors=True``); feed back to ``upsert_exact``."""
    next: ListCursor | None
    """Cursor for the next page; ``None`` once exhausted (a filtered last page can be empty)."""

ScrubCursor = tuple[int, int, int, int]
"""Opaque ``(main gen_id, chunk id or 0 for Main, file, block)`` resume point returned by
``VerifiedStore.scrub``."""

class ScrubIssue(TypedDict):
    file: str
    block: int | None
    """Damaged 64 KiB block, or ``None`` when the whole file is unreadable or resized."""
    detail: str

class ScrubProgress(TypedDict):
    gen_id: int
    has_checksums: bool
    restarted: bool
    """The cursor came from an older Main generation, so this step started over."""
    blocks_checked: int
    bytes_checked: int
    issues: list[ScrubIssue]
    next: ScrubCursor | None
    """Pass back as ``cursor``; ``None`` once Main and every delta chunk are scrubbed."""

class SearchCertificate:
    """Counts and bounds from the trichotomy that certified a Top-k result (read-only)."""

    @property
    def k(self) -> int:
        """Requested number of results."""
    @property
    def total_docs(self) -> int:
        """Number of candidate documents considered."""
    @property
    def sure_winners_count(self) -> int:
        """Documents proven in the Top-k by quantized bounds alone."""
    @property
    def boundary_rescore_count(self) -> int:
        """Documents on the decision boundary that required exact rescoring."""
    @property
    def exact_reads_performed(self) -> int:
        """Number of exact INT16 reads performed."""
    @property
    def pruned_count(self) -> int:
        """Documents pruned without an exact read."""
    @property
    def boundary_empty(self) -> bool:
        """True if the INT8 intervals alone decided the top-k set (no boundary rescore).
        The sure winners are still read to report exact scores."""
    @property
    def tau(self) -> int:
        """Integer score threshold separating winners from pruned documents."""
    @property
    def sigma(self) -> int:
        """Integer residual error bound used for certification."""
    @property
    def ties_beyond_k(self) -> int:
        """Candidates tied with the k-th returned exact key but not returned.

        ``0`` when fewer than ``k`` candidates exist or with ``with_ties=True`` and no cap.
        """
    @property
    def postings_scored(self) -> int | None:
        """Sparse postings scored by ``search_hybrid``; ``None`` for the dense searches."""
    @property
    def pruning_rate(self) -> float:
        """Fraction of documents pruned (``1.0`` when there are no documents)."""
    @property
    def exact_read_savings(self) -> float:
        """Fraction of exact reads avoided (``1.0`` when there are no documents)."""
    def __repr__(self) -> str: ...

class SearchResult(NamedTuple):
    """Hits and certificate of ``search``, ``search_mmr`` and each row of ``search_batch``."""

    hits: list[SearchHit]
    certificate: SearchCertificate

class SparseSearchResult(NamedTuple):
    """Hits and posting statistics of ``search_sparse``."""

    hits: list[SparseHit]
    stats: SparseStats

class HybridSearchResult(NamedTuple):
    """Hits and certificate of ``search_hybrid``; ``certificate.postings_scored`` is set."""

    hits: list[HybridHit]
    certificate: SearchCertificate

class VerifiedIndex:
    """Immutable Top-k index over float32 vectors, addressed by row position.

    Each row is stored as unit-length INT16 codes and its length is discarded, so scores are
    cosine, exact relative to `INT16` brute force; equal scores go to the lower row. Use
    ``VerifiedStore`` for dot or L2, string ids, payload filters or a WAL.
    """

    @staticmethod
    def from_numpy(
        embeddings: NDArray[np.float32],
        mmap_path: str | None = None,
    ) -> VerifiedIndex:
        """Build a verified index from a 2D float32 NumPy array `(N, dim)`."""
    def save(self, dir_path: str) -> None:
        """Persist `index.ufv` and `exact_i16.bin` to `dir_path`."""
    @staticmethod
    def load(dir_path: str, mmap: bool = True) -> VerifiedIndex:
        """Load a persisted index from `dir_path` (`index.ufv` + `exact_i16.bin`)."""
    @property
    def dim(self) -> int: ...
    @property
    def padded_dim(self) -> int: ...
    @property
    def quantized_ram_bytes(self) -> int: ...
    @property
    def exact_store_bytes(self) -> int: ...
    @property
    def is_mmap_backed(self) -> bool: ...
    def __len__(self) -> int: ...
    def search(
        self,
        query: NDArray[np.float32],
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate]:
        """Top-k for one float32 query `(dim,)`, exact relative to `INT16` brute force."""
    def search_timed(
        self,
        query: NDArray[np.float32],
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate, dict[str, int]]:
        """`search` plus wall time per pass in ns: prepare / scan / refine / exact / total.

        A benchmarking aid; the ids, scores and certificate equal `search`.
        """
    def search_batch(
        self,
        queries: NDArray[np.float32],
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], list[SearchCertificate]]:
        """Top-k for each row of a float32 batch `(Q, dim)`, exact relative to `INT16` brute force.

        Pass 1 scans each code tile once for up to 8 queries; every row equals `search`.
        """
    def search_batch_filtered(
        self,
        queries: NDArray[np.float32],
        allowed_ids: NDArray[np.int64],
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], list[SearchCertificate]]:
        """Batched `search_filtered` over `(Q, dim)` queries sharing one `allowed_ids`.

        Each 128-candidate slice is scored for every query while its codes are cached;
        every row equals `search_filtered` on that query.
        """
    def search_filtered(
        self,
        query: NDArray[np.float32],
        allowed_ids: NDArray[np.int64],
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate]:
        """Top-k over `allowed_ids` (1D int64 array), exact relative to `INT16` brute force
        over those ids.

        Raises:
            UltrafineIndexError: an id is out of range.
            UltrafineValueError: duplicate ids, non-finite query or wrong dimension.
        """
    def search_filtered_mask(
        self,
        query: NDArray[np.float32],
        mask: NDArray[np.bool_],
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate]:
        """Top-k over the rows where `mask` (1D bool, length `len(index)`) is true, exact
        relative to `INT16` brute force."""
    def exact_brute_force(
        self,
        query: NDArray[np.float32],
        k: int = 10,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        """Exact brute-force `INT16`-ref Top-k search (ground-truth oracle for verification/benchmarking)."""

class VerifiedStore:
    """Mutable, optionally persistent vector store with payloads, filters and a WAL.

    The metric (``cosine``, ``dot`` or ``l2``) is fixed per store. Hits are best first, ties by
    ``id`` ascending in UTF-8 byte order.

    ``threads`` (constructors) is the store's thread budget: ``None`` uses rayon's global
    pool, ``1`` runs every scan on the calling thread and never starts a thread (fork-safe),
    ``n > 1`` starts one pool of ``n`` threads for this store (not fork-safe). ``threads`` on a
    search caps that query's share of the budget (``1``: inline). ``0`` raises
    ``UltrafineValueError``.

    ``mmap`` (directory stores) maps the ``INT16`` exact rows instead of reading them into
    memory. ``durability`` (writable directory stores) is ``"wal"`` or ``"manual"``; see
    ``Durability``.

    Raises:
        StoreLockedError: (constructor / ``load``) another writer holds the directory.
        CorruptIndexError: (``load``) on-disk index or WAL is corrupt.
        OSError: other I/O failures.
        UltrafineValueError: invalid arguments, filters or vectors.
    """

    def __init__(
        self,
        name: str = "default",
        dim: int | None = None,
        metric: Metric = "cosine",
        *,
        persist_dir: str | None = None,
        durability: Durability = "wal",
        mmap: bool = True,
        fsync_policy: FsyncPolicy = "every_op",
        fsync_batch_size: int = 64,
        fsync_batch_ms: int | None = None,
        wal_max_bytes: int = ...,
        wal_max_ops: int = ...,
        auto_compact_tombstone_ratio: float | None = None,
        sparse_scale: int | None = None,
        threads: int | None = None,
    ) -> None:
        """A new store: in memory, or in ``persist_dir`` (created if missing).

        Raises:
            FileExistsError: ``persist_dir`` already holds a store (use ``load`` or
                ``open_or_create``).
        """
    @staticmethod
    def load(
        dir_path: str,
        *,
        mmap: bool = True,
        durability: Durability = "wal",
        fsync_policy: FsyncPolicy = "every_op",
        fsync_batch_size: int = 64,
        fsync_batch_ms: int | None = None,
        wal_max_bytes: int = ...,
        wal_max_ops: int = ...,
        auto_compact_tombstone_ratio: float | None = None,
        sparse_scale: int | None = None,
        threads: int | None = None,
    ) -> VerifiedStore:
        """Open the existing store in `dir_path` for writing, replaying its WAL."""
    @staticmethod
    def in_memory(
        name: str = "memory",
        dim: int | None = None,
        metric: Metric = "cosine",
        *,
        threads: int | None = None,
    ) -> VerifiedStore:
        """A store with no directory and no WAL; ``dim=None`` infers it on first upsert."""
    @staticmethod
    def open_readonly(
        dir_path: str,
        *,
        mmap: bool = True,
        at_seq: int | None = None,
        threads: int | None = None,
    ) -> VerifiedStore:
        """Open a persisted store read-only under a shared lock.

        With ``at_seq``, replay only WAL ops with ``seq <= at_seq`` (a point-in-time view);
        reachable seqs run from the last checkpoint's ``last_seq`` to the final WAL frame,
        anything else raises ``UltrafineValueError``.

        Any number of read-only handles may coexist, but they exclude (and are excluded by) a
        writer: ``StoreLockedError`` is raised on conflict. Never modifies the directory (a
        torn WAL tail is skipped in memory, not repaired). All mutations raise
        ``ReadOnlyStoreError``. If the directory has no ``.lock`` file, no lock is taken.
        """
    @staticmethod
    def open_or_create(
        name: str,
        dir_path: str,
        dim: int | None = None,
        metric: Metric | None = None,
        *,
        durability: Durability = "wal",
        mmap: bool = True,
        fsync_policy: FsyncPolicy = "every_op",
        fsync_batch_size: int = 64,
        fsync_batch_ms: int | None = None,
        wal_max_bytes: int = ...,
        wal_max_ops: int = ...,
        auto_compact_tombstone_ratio: float | None = None,
        sparse_scale: int | None = None,
        threads: int | None = None,
    ) -> VerifiedStore:
        """Open the store at `dir_path` if it exists, otherwise create it (metric ``cosine``
        unless given).

        Raises:
            UltrafineValueError: ``dim`` or ``metric`` is given and differs from the existing
                store's.
        """
    def upsert(
        self,
        vectors: ArrayLike | Sequence[Sequence[float]],
        payloads: Sequence[Mapping[str, object] | None] | None = None,
        ids: Sequence[str | None] | None = None,
        doc_ids: Sequence[str | None] | None = None,
        sparse: Sequence[SparseInput | None] | None = None,
    ) -> list[str]:
        """Insert or replace records; returns the record ids (generated when not given).

        ``sparse`` optionally gives each record a sparse part (see ``search_sparse``).
        """
    def upsert_exact(
        self,
        codes: NDArray[np.int16],
        norms_q20: NDArray[np.uint64],
        ids: Sequence[str],
        payloads: Sequence[Mapping[str, object] | None] | None = None,
        doc_ids: Sequence[str | None] | None = None,
        sparse: Sequence[SparseInput | None] | None = None,
    ) -> list[str]:
        """Insert or replace records from exact INT16 codes + Q20.20 norms (as exported by
        ``list_page(with_vectors=True)``); the round trip is bit-identical, scores included.

        Codes must lie in ``[-S_REF, S_REF]`` and ``norms_q20`` below ``2**40`` (``‖x‖ < 2**20``).
        ``sparse`` rows are the stored integer weights (``list_page``'s ``sparse``), never rescaled.
        """
    def update(
        self,
        id: str,
        vector: ArrayLike | None = None,
        payload: Mapping[str, object] | None = None,
    ) -> bool:
        """Replace the vector and/or payload of an existing record; False if missing."""
    def delete(self, ids: Sequence[str]) -> int:
        """Delete records by id; returns the number deleted."""
    def purge_expired(self) -> int:
        """Delete every record whose ``expires_at_ms <= now_ms()`` (ordinary deletes in the WAL).

        Expired records are already hidden from search/get/list/count, so this only reclaims
        space; returns the number purged.
        """
    def set_clock(self, now_ms: int | None = None) -> None:
        """Freeze the TTL clock at ``now_ms`` (Unix ms), or restore the system clock."""
    def now_ms(self) -> int:
        """The TTL clock's current time in Unix milliseconds."""
    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all records of a document; returns the number deleted."""
    def delete_by_filter(self, filter: FilterLike) -> int:
        """Delete all records matching ``filter``; returns the number deleted."""
    def get(self, id: str) -> StoredRecord | None:
        """Fetch one record by id, or None."""
    def get_many(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Fetch the existing records among `ids`."""
    def search(
        self,
        query: ArrayLike,
        k: int = 10,
        *,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[str] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
    ) -> SearchResult:
        """Top-k with optional filters, exact relative to `INT16` brute force over the
        matching records.

        Hits are ordered by (exact score desc, id asc). ``with_ties=True`` also returns every
        candidate whose exact key equals the k-th hit's (all of them, or up to ``max_results``
        hits in total, which must be ``> k``). ``max_results`` without ``with_ties`` is rejected.
        """
    def search_batch(
        self,
        queries: ArrayLike | Sequence[Sequence[float]],
        k: int = 10,
        *,
        filter: FilterLike | None = None,
        filters: Sequence[FilterLike | None] | None = None,
        allowed_ids: Sequence[str] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
    ) -> list[SearchResult]:
        """`search` for each row of `queries`, with one shared scan; options as in `search`.

        The filter is resolved once per batch (one TTL snapshot). Cosine stores score up to 8
        queries per read of each code tile. Every row equals `search` on that query.

        ``filters`` gives each query its own filter (``None``: unfiltered) in place of
        ``filter``: queries with equal filters share one scan, and groups whose filter
        keeps few records run side by side on one thread each.
        """
    def search_mmr(
        self,
        query: ArrayLike,
        k: int = 10,
        *,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[str] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        threads: int | None = None,
    ) -> SearchResult:
        """Maximal-marginal-relevance search over the `fetch_k` nearest candidates (cosine stores).

        Relevance and redundancy are both cosine. Dot and L2 stores raise ``ValueError``.
        """
    def clear(self) -> None:
        """Remove all records."""
    def compact(self) -> None:
        """Rebuild storage, dropping tombstones; ordered by ``cluster_key`` when one is set."""
    def cluster_by(self, field: str | None) -> None:
        """Set the cluster key to `field` and compact, or with ``None`` clear it.

        Every later compaction (``compact`` and tombstone-ratio auto-compaction) orders records
        by the key of `field`: keywords by UTF-8 bytes, numbers and datetimes numerically,
        ``False < True``; records with a missing, null, array or other-typed value last; ties
        keep their previous order. A filter on `field` then scans contiguous rows. Search
        results, ``state_hash`` and filter counts are unchanged; list cursors taken before
        are invalidated. Stored in ``manifest.json`` like ``set_metadata``. While `field` has
        no payload index, compactions keep the current order.

        Raises ``ValueError`` when `field` has no payload index, and the errors of ``compact``.
        """
    @property
    def cluster_key(self) -> str | None:
        """The payload field compaction orders records by, or ``None``."""
    def save(self, dir_path: str) -> None:
        """Persist the store to `dir_path`."""
    def snapshot(self, dir_path: str) -> None:
        """Write a consistent snapshot to `dir_path`."""
    def backup(self, dest: str) -> int:
        """Live backup into a new or empty directory: hard-link the current generation and copy
        the WAL up to this handle's ``last_seq`` (returned). Needs a WAL-persisted store; use
        ``snapshot`` otherwise. On ``open_readonly(dir, at_seq=N)`` it backs up the state at N.
        """
    def patch_payload(self, id: str, patch: Mapping[str, object]) -> bool:
        """Merge `patch` into a record's payload; False if the record is missing."""
    def create_payload_index(self, field: str, kind: PayloadIndexKind) -> None:
        """Create a payload index on `field`."""
    def drop_payload_index(self, field: str) -> bool:
        """Drop the payload index on `field`; False if none existed."""
    def list_payload_indexes(self) -> dict[str, str]:
        """Map of indexed field name to index kind."""
    def count(self, filter: FilterLike | None = None) -> int:
        """Count records, optionally restricted by a JSON filter."""
    @property
    def sparse_scale(self) -> int | None:
        """Float → integer sparse weight scale, fixed per collection once persisted."""
    def search_sparse(
        self,
        query: SparseInput,
        k: int = 10,
        *,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[str] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
    ) -> SparseSearchResult:
        """Exact sparse top-k by integer dot product; only records scoring > 0 are returned,
        ordered by (score desc, id asc). Equal to brute force. ``with_ties`` / ``max_results`` as in ``search``; the count of k-th-score
        ties left out is ``stats["ties_beyond_k"]``."""
    def search_hybrid(
        self,
        query: ArrayLike,
        sparse: SparseInput,
        k: int = 10,
        *,
        w_dense: int = 1,
        w_sparse: int = 1,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[str] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
    ) -> HybridSearchResult:
        """Exact linear hybrid top-k (cosine stores), ranked by
        ``w_dense * cos + w_sparse * sparse`` over every candidate (not a fusion of two truncated
        lists), ties by id. ``w_dense`` / ``w_sparse`` are integers in ``0..2**32`` over the
        presented scores: ``cos`` in ``[-1, 1]``, ``sparse`` the integer ``search_sparse`` score.
        Options as in ``search``, without ``score_threshold``, ``threshold_on_raw`` and
        ``dedup_by_doc_id``."""
    def get_sparse(self, id: str) -> SparseRow | None:
        """The stored sparse part of a visible record, or ``None``.

        Raises:
            StorePoisonedError: the handle is poisoned."""
    def state_hash(self, now_ms: int | None = None) -> bytes:
        """32-byte BLAKE3 fingerprint of the logical live state.

        Equal iff two stores hold the same visible records (id, doc_id, exact vector, norm,
        payload), regardless of upsert order, deletes, ``compact()``, checkpoints, reopen or
        mmap. Payload key order and ``-0.0`` vs ``0.0`` do not matter; payload indexes are not
        state. Records expired at ``now_ms`` (default: the store clock) are excluded, so
        replicas should pass one shared instant.
        """
    def stats(self) -> StoreStats:
        """Detailed storage and query statistics."""
    def verify(self) -> VerifyReport:
        """Read-only integrity scan of this store's directory.

        Re-checks every ``payloads.bin`` frame (CRC32 + JSON), every WAL frame (CRC32,
        sequence, decoding), the ``index.ufv`` / ``exact_i16.bin`` header and layout sizes,
        and every 64 KiB block of every generation file against ``checksums.bin`` (older
        generations without it report ``"unchecked"``). Damage is reported, not raised.
        Only flushed WAL frames are seen. Raises ``UltrafineValueError`` for in-memory stores.
        """
    def scrub(
        self, cursor: ScrubCursor | None = None, max_bytes: int = 64 * 1024 * 1024
    ) -> ScrubProgress:
        """Re-hash up to ``max_bytes`` (at least one block) of Main and its delta chunks.

        Resume with ``cursor=progress["next"]`` until it is ``None``; each call holds the
        read lock only for its own budget. Raises ``CorruptIndexError`` if ``checksums.bin``
        itself is damaged and ``UltrafineValueError`` for in-memory stores.
        """
    @staticmethod
    def verify_dir(dir_path: str) -> VerifyReport:
        """Like ``verify()`` without opening the store (works on stores too damaged to open).

        Takes a shared lock, so raises ``StoreLockedError`` while a writer is open.
        """
    def checkpoint(self) -> None:
        """Write a checkpoint and truncate the WAL."""
    def flush(self) -> None:
        """Flush pending WAL writes to disk."""
    def close(self) -> None:
        """Sync the WAL and release the directory lock. Idempotent.

        If the final sync fails the store is poisoned, closed anyway and the error raised; the
        sync is never retried. Reopen the store to recover what reached disk.
        """
    def __enter__(self) -> VerifiedStore: ...
    @property
    def closed(self) -> bool:
        """True once ``close()`` (or leaving a ``with`` block) has completed."""
    @property
    def read_only(self) -> bool:
        """True if opened via ``open_readonly``; mutations raise ``ReadOnlyStoreError``."""
    @property
    def metadata(self) -> dict[str, str]:
        """User metadata stored in ``manifest.json`` (a copy; empty if unset)."""
    def set_metadata(self, mapping: dict[str, str]) -> None:
        """Replace all user metadata (<=64 keys, keys 1..=128 bytes, values <=4096 bytes).

        Persisted by rewriting only the manifest's metadata when a manifest exists; a fresh
        ``auto_persist`` store checkpoints instead. Raises ``StoreClosedError`` after close.
        """
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_val: BaseException | None = None,
        _exc_tb: TracebackType | None = None,
    ) -> bool: ...
    def info(self) -> StoreInfo:
        """Brief store summary."""
    def __len__(self) -> int: ...
    def __repr__(self) -> str:
        """``VerifiedStore('name', path=..., count=..., dim=..., metric=..., mmap=...)``; appends
        ``read_only=True`` / ``closed=True`` when set. Strings use Python ``repr()`` quoting."""
    @property
    def dim(self) -> int | None: ...
    @property
    def metric(self) -> Metric: ...
    @property
    def is_mmap_backed(self) -> bool: ...
    @property
    def gen_id(self) -> int: ...
    @property
    def last_seq(self) -> int: ...
    @property
    def is_payload_disk_backed(self) -> bool: ...
    def list(
        self,
        filter: FilterLike | None = None,
        limit: int | None = None,
    ) -> builtins.list[StoredRecord]:
        """List records, optionally filtered and limited."""
    def list_page(
        self,
        filter: FilterLike | None = None,
        limit: int = 1000,
        cursor: ListCursor | None = None,
        with_vectors: bool = False,
    ) -> ListPage:
        """One page of records in slot order; pass the returned ``next`` as ``cursor``.

        Each page costs O(limit), not O(n). Records unchanged during the walk appear exactly
        once; a record re-upserted mid-walk may appear again (it moves to a later slot).
        ``compact()``, ``clear()`` or reopening invalidates cursors (``UltrafineValueError``).

        Example::

            cursor = None
            while True:
                page = store.list_page(limit=4096, cursor=cursor, with_vectors=True)
                ...
                if (cursor := page["next"]) is None:
                    break
        """

def _close_open_stores() -> None:
    """Close every store this process still has open (registered with ``atexit``)."""

def set_fsync_enabled(enabled: bool) -> None:
    """Enable (default) or disable every fsync / fdatasync barrier, process-wide.

    Disabled, nothing is synced: not WAL appends, checkpoints, index / payload / manifest
    writes or directories (stronger than ``fsync_policy="none"``, which still syncs on
    checkpoint). Files stay crash-consistent (checksums, atomic renames) but not crash-durable:
    an OS crash or power loss can lose recent writes. For test suites and throwaway runs.
    """

def fsync_enabled() -> bool:
    """Whether durability barriers are currently issued."""


class FusedHit(TypedDict):
    id: str
    num: int
    den: int
    """The exact fused score is ``num / den`` (reduced); order and ties use the fraction."""
    score: float
    """``num / den`` as a float, for display only."""
    ranks: list[int | None]
    """1-based rank in each input list, ``None`` where absent."""

def rrf_fuse(
    lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[int] | None = None,
    limit: int | None = None,
) -> list[FusedHit]:
    """Exact weighted Reciprocal Rank Fusion: ``sum_m w_m / (k + rank_m)`` over the lists
    holding each id, compared by exact integer cross-multiplication, ties by id. The result is
    independent of the order of ``lists``. Raises ``UltrafineValueError`` on a repeated id
    within a list or inputs that could overflow the exact comparison (e.g. many long lists)."""
