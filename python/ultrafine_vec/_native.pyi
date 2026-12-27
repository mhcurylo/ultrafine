"""Type stubs for the compiled PyO3 extension ``ultrafine_vec._native``."""

from __future__ import annotations

import builtins
import os
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Final, Literal, NamedTuple, TypedDict, final, overload

import numpy as np
from numpy.typing import NDArray

from .types import (
    Durability,
    FilterLike,
    FloatArray,
    FsyncPolicy,
    FusedHit,
    HybridHit,
    ListCursor,
    ListPage,
    ListPageWithVectors,
    MatrixLike,
    Metric,
    PayloadIndexKind,
    RecordId,
    RecordIdLike,
    ScrubCursor,
    ScrubProgress,
    SearchHit,
    SparseHit,
    SparseInput,
    SparseRow,
    SparseStats,
    StoredRecord,
    StoreInfo,
    StoreStats,
    VectorLike,
    VerifyReport,
)

__all__ = [
    "UltrafineError",
    "UltrafineValueError",
    "UltrafineIndexError",
    "StoreLockedError",
    "StoreClosedError",
    "StorePoisonedError",
    "_close_open_stores",
    "_restore_certificate",
    "ReadOnlyStoreError",
    "CorruptIndexError",
    "UnsupportedFormatError",
    "_VerifiedIndex",
    "VerifiedStore",
    "StoreView",
    "SearchCertificate",
    "SearchResult",
    "SparseSearchResult",
    "HybridSearchResult",
    "BLOCK_SIZE",
    "S_REF",
    "set_fsync_enabled",
    "fsync_enabled",
    "rrf_fuse",
    "record_id_from_name",
]

class UltrafineError(Exception):
    """Base class of every error raised by ultrafine-vec (``except UltrafineError``).

    Raised directly for internal errors: a panic in the native core is caught at the
    FFI boundary and re-raised as ``UltrafineError("internal error (caught panic): ...")``.
    """

class UltrafineValueError(UltrafineError, builtins.ValueError):
    """Invalid dimension, vector, record id, parameter, mask or filter."""

class UltrafineIndexError(UltrafineError, builtins.IndexError):
    """A ``_VerifiedIndex`` row position is out of range. No public call raises it."""

class StoreLockedError(UltrafineError, builtins.BlockingIOError):
    """The store directory is locked by another writer."""

class StoreClosedError(UltrafineError, builtins.ValueError):
    """A write to a closed store, or a read of a closed view."""

class StorePoisonedError(UltrafineError, builtins.OSError):
    """An earlier failure may have left memory and disk different (a WAL write or sync, or the
    switch to a new checkpoint), so the handle refuses reads and writes. Close and reopen it."""

class ReadOnlyStoreError(UltrafineError, builtins.PermissionError):
    """A mutation was attempted on a store opened with ``open_readonly``."""

class CorruptIndexError(UltrafineError, builtins.OSError):
    """Index, store or WAL data on disk is corrupt or incomplete."""

class UnsupportedFormatError(UltrafineError, builtins.OSError):
    """This build does not read the on-disk format version of the store. Nothing in it was modified.
    Convert a store written before 0.4.0 with ``ultrafine-migrate``, or rebuild it from its source
    data."""

# I/O failures are raised as plain ``OSError`` (with ``errno`` set when available).

BLOCK_SIZE: Final[int]
"""Quantization block size (number of dimensions per INT8 block)."""

S_REF: Final[int]
"""Scale of the INT16 reference quantization."""

@final
class SearchCertificate:
    """How a top-k was decided: counts and integer bounds of the scan (read-only).

    Certificates with equal fields are equal. They can be pickled and copied.
    """

    @property
    def k(self) -> int:
        """Size of the top set the scan decided: the requested ``k``, or more when
        ``dedup_by_doc_id`` or ``score_threshold`` makes the store fetch extra candidates, at most
        ``total_docs``."""
    @property
    def total_docs(self) -> int:
        """Number of candidate documents considered."""
    @property
    def sure_winners_count(self) -> int:
        """Documents placed in the top-k by their INT8 score bounds alone."""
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
        """The k-th largest lower score bound; documents whose upper bound is below it are pruned."""
    @property
    def sigma(self) -> int:
        """The (k+1)-th largest upper score bound; documents whose lower bound is above it are
        sure winners."""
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
    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __reduce__(
        self,
    ) -> tuple[Callable[[tuple[object, ...]], SearchCertificate], tuple[tuple[object, ...]]]: ...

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

class _SearchTimings(TypedDict):
    """Wall time of each pass of ``_VerifiedIndex.search_timed``, in nanoseconds."""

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

@final
class _VerifiedIndex:
    """Immutable Top-k index over float32 or float64 vectors, addressed by row position. Not part
    of the public API: it is for this project's tests and benchmarks, and can change in any release.

    Each row is stored as unit-length INT16 codes and its length is discarded, so scores are
    cosine, exact relative to `INT16` brute force; equal scores go to the lower row. Use
    ``VerifiedStore`` for dot or L2, record ids, payload filters or a WAL.

    Raises:
        TypeError: an array has another dtype or number of dimensions.
        UltrafineValueError: an array is not contiguous, a query is not finite or has another
            dimension than the index, ``threads`` is ``0``, or an option is out of range.
    """

    @staticmethod
    def from_numpy(
        embeddings: FloatArray,
        /,
        *,
        mmap_path: str | os.PathLike[str] | None = None,
    ) -> _VerifiedIndex:
        """Build an index from `(N, dim)` rows; with `mmap_path` the exact rows live in that file.

        Raises:
            UltrafineValueError: ``dim`` is ``0``, or `embeddings` is not C-contiguous or finite.
            OSError: `mmap_path` cannot be written.
        """
    def save(self, path: str | os.PathLike[str], /) -> None:
        """Write `index.ufv` and `exact_i16.bin` to the directory `path`.

        Raises:
            OSError: a file cannot be written.
        """
    @staticmethod
    def load(path: str | os.PathLike[str], /, *, mmap: bool = True) -> _VerifiedIndex:
        """Load the index saved in the directory `path`.

        The CRC32 of `index.ufv` is checked, which finds damage but not a deliberate edit that
        updates it. `exact_i16.bin` is checked for its length only.

        Raises:
            CorruptIndexError: `index.ufv` is damaged or of another version, or `exact_i16.bin`
                has the wrong length.
            OSError: a file is missing or cannot be read.
        """
    @property
    def dim(self) -> int:
        """Dimension of the rows."""
    @property
    def padded_dim(self) -> int:
        """``dim`` rounded up to a multiple of ``BLOCK_SIZE``."""
    @property
    def quantized_ram_bytes(self) -> int:
        """Bytes of memory the INT8 codes and their per-row bounds take."""
    @property
    def exact_store_bytes(self) -> int:
        """Bytes of the exact INT16 rows, in memory or in the mapped file."""
    @property
    def is_mmap_backed(self) -> bool:
        """True if the exact INT16 rows are read from a memory-mapped file."""
    def __len__(self) -> int: ...
    def search(
        self,
        query: FloatArray,
        /,
        *,
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate]:
        """Top-k for one query `(dim,)`, exact relative to `INT16` brute force."""
    def search_timed(
        self,
        query: FloatArray,
        /,
        *,
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate, _SearchTimings]:
        """`search` plus the wall time of each pass.

        A benchmarking aid; the ids, scores and certificate equal `search`.
        """
    def search_batch(
        self,
        queries: FloatArray,
        /,
        *,
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], list[SearchCertificate]]:
        """Top-k for each row of a batch `(Q, dim)`, exact relative to `INT16` brute force.

        Pass 1 reads the codes once for up to 8 queries; every row equals `search`.
        """
    def search_batch_filtered(
        self,
        queries: FloatArray,
        allowed_ids: NDArray[np.int64],
        /,
        *,
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], list[SearchCertificate]]:
        """Batched `search_filtered` over `(Q, dim)` queries sharing one `allowed_ids`.

        Each 128-candidate slice is scored for every query while its codes are cached;
        every row equals `search_filtered` on that query.

        Raises:
            UltrafineIndexError: a row in `allowed_ids` is out of range.
            UltrafineValueError: `allowed_ids` repeats a row.
        """
    def search_filtered(
        self,
        query: FloatArray,
        allowed_ids: NDArray[np.int64],
        /,
        *,
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate]:
        """Top-k over the rows in `allowed_ids` (1D int64 array), exact relative to `INT16`
        brute force over those rows.

        Raises:
            UltrafineIndexError: a row in `allowed_ids` is out of range.
            UltrafineValueError: `allowed_ids` repeats a row.
        """
    def search_filtered_mask(
        self,
        query: FloatArray,
        mask: NDArray[np.bool_],
        /,
        *,
        k: int = 10,
        threads: int | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], SearchCertificate]:
        """Top-k over the rows where `mask` (1D bool, length `len(index)`) is true, exact
        relative to `INT16` brute force.

        Raises:
            UltrafineValueError: `mask` has another length than the index.
        """
    def exact_brute_force(
        self,
        query: FloatArray,
        /,
        *,
        k: int = 10,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        """Exact brute-force `INT16`-ref Top-k search (ground-truth oracle for verification/benchmarking)."""

@final
class VerifiedStore:
    """Mutable, optionally persistent vector store with payloads, filters and a WAL.

    The same live records (ids included), query and options give the same hits, order and score
    bits, whatever the write history, thread count, batch size or CPU. Hits are best first, ties by
    ``id`` ascending as a 128-bit number. The metric (``cosine``, ``dot`` or ``l2``) is fixed per
    store.

    ``threads`` (constructors) is the store's thread budget: ``None`` uses rayon's global
    pool, ``1`` runs every scan on the calling thread and never starts a thread, ``n > 1`` starts
    one pool of ``n`` threads for this store. A process forked after a pool has started has none
    of its threads: the stores of that pool work on the calling thread there. Do not
    fork while another thread is in a call on the store: the child inherits the locks that call
    holds. ``threads`` on a search caps that query's share of the budget (``1``: inline). ``0`` raises
    ``UltrafineValueError``. The default is for one caller at a time: when several Python threads
    search at once, pass ``threads=1`` to each search, or their scans queue in the shared pool.

    ``mmap`` (directory stores) maps the ``INT16`` exact rows instead of reading them into
    memory. ``durability`` (writable directory stores) is ``"wal"`` or ``"manual"``; see
    ``Durability``. ``fsync_batch_size`` (default 64) and ``fsync_batch_ms`` need
    ``fsync_policy="batched"``. A checkpoint runs once the WAL holds ``wal_max_bytes`` (default
    16 MiB) or ``wal_max_ops`` (default 4096).

    Raises:
        TypeError: any method, for an argument of the wrong type, such as a payload that is not a
            mapping or holds ``bytes``, a ``bool`` for a number, or an integer array of vectors.
        UltrafineValueError: any method, for a malformed record id or filter, a vector that is not
            finite or has another dimension than the store, an option out of range, or a payload or
            filter value that JSON does not have, such as a ``datetime``, a ``set`` or a NumPy
            scalar.
        StorePoisonedError: any read or write after a failure that may have left memory and disk
            different, such as a failed WAL write or sync.
        CorruptIndexError: any read of a damaged payload from disk.
        StoreClosedError: any write after ``close()``.
        ReadOnlyStoreError: any write on a store from ``open_readonly``.
        OSError: any I/O failure.
    """

    def __new__(
        cls,
        *,
        path: str | os.PathLike[str] | None = None,
        name: str = "default",
        dim: int | None = None,
        metric: Metric = "cosine",
        durability: Durability | None = None,
        mmap: bool | None = None,
        fsync_policy: FsyncPolicy | None = None,
        fsync_batch_size: int | None = None,
        fsync_batch_ms: int | None = None,
        wal_max_bytes: int | None = None,
        wal_max_ops: int | None = None,
        auto_compact_tombstone_ratio: float | None = None,
        sparse_scale: int | None = None,
        threads: int | None = None,
    ) -> VerifiedStore:
        """A new store: in memory, or in the directory ``path`` (created if missing). ``dim=None``
        takes the dimension of the first upsert.

        ``durability``, ``mmap``, ``fsync_policy``, ``fsync_batch_*`` and ``wal_max_*`` need
        ``path``; ``None`` is the default of ``open_or_create``.

        Raises:
            UltrafineValueError: one of those options is given without ``path``.
            FileExistsError: ``path`` already holds a store (use ``load`` or ``open_or_create``).
            StoreLockedError: another handle has ``path`` open.
        """
    @staticmethod
    def load(
        path: str | os.PathLike[str],
        /,
        *,
        mmap: bool = True,
        durability: Durability = "wal",
        fsync_policy: FsyncPolicy = "every_op",
        fsync_batch_size: int | None = None,
        fsync_batch_ms: int | None = None,
        wal_max_bytes: int = 16777216,
        wal_max_ops: int = 4096,
        auto_compact_tombstone_ratio: float | None = None,
        sparse_scale: int | None = None,
        threads: int | None = None,
    ) -> VerifiedStore:
        """Open the existing store in the directory `path` for writing, replaying its WAL.

        Raises:
            FileNotFoundError: `path` holds no store.
            StoreLockedError: another handle has `path` open.
            UnsupportedFormatError: this build does not read the on-disk format version of the store.
            CorruptIndexError: a file is damaged or missing.
        """
    @staticmethod
    def in_memory(
        *,
        name: str = "memory",
        dim: int | None = None,
        metric: Metric = "cosine",
        threads: int | None = None,
    ) -> VerifiedStore:
        """A store with no directory and no WAL; ``dim=None`` infers it on first upsert."""
    @staticmethod
    def open_readonly(
        path: str | os.PathLike[str],
        /,
        *,
        mmap: bool = True,
        at_seq: int | None = None,
        threads: int | None = None,
    ) -> VerifiedStore:
        """Open a persisted store read-only under a shared lock.

        With ``at_seq``, replay only WAL ops with ``seq <= at_seq`` (a point-in-time view);
        reachable seqs run from the last checkpoint's ``last_seq`` to the final WAL frame.

        A store whose WAL lost synced writes to damage does not open; the error names the last
        seq before the damage. ``open_readonly(path, at_seq=seq).backup(new_path)`` makes a
        writable copy up to there.

        Any number of read-only handles may coexist, but they exclude (and are excluded by) a
        writer. Never modifies the directory (a torn WAL tail is skipped in memory, not
        repaired). If the directory has no ``.lock`` file, no lock is taken.

        Raises:
            FileNotFoundError: `path` holds no store.
            StoreLockedError: a writer has `path` open.
            UnsupportedFormatError: this build does not read the on-disk format version of the store.
            CorruptIndexError: a file is damaged or missing.
            UltrafineValueError: ``at_seq`` is not reachable.
        """
    @staticmethod
    def open_or_create(
        path: str | os.PathLike[str],
        /,
        *,
        name: str = "default",
        dim: int | None = None,
        metric: Metric | None = None,
        durability: Durability = "wal",
        mmap: bool = True,
        fsync_policy: FsyncPolicy = "every_op",
        fsync_batch_size: int | None = None,
        fsync_batch_ms: int | None = None,
        wal_max_bytes: int = 16777216,
        wal_max_ops: int = 4096,
        auto_compact_tombstone_ratio: float | None = None,
        sparse_scale: int | None = None,
        threads: int | None = None,
    ) -> VerifiedStore:
        """Open the store in the directory `path` if there is one, otherwise create it (metric
        ``cosine`` unless given). An existing store keeps its own ``name``.

        Raises:
            UltrafineValueError: ``dim``, ``metric`` or ``sparse_scale`` is given and differs
                from the existing store's.
            StoreLockedError: another handle has `path` open.
            UnsupportedFormatError: this build does not read the on-disk format version of the store.
            CorruptIndexError: a file is damaged or missing.
        """
    def upsert(
        self,
        vectors: MatrixLike,
        /,
        *,
        payloads: Sequence[Mapping[str, object] | None] | None = None,
        ids: Sequence[RecordIdLike | None] | None = None,
        doc_ids: Sequence[str | None] | None = None,
        sparse: Sequence[SparseInput | None] | None = None,
    ) -> builtins.list[RecordId]:
        """Insert or replace records; returns the record ids. A missing id becomes a random
        (version 4) UUID.

        ``sparse`` optionally gives each record a sparse part (see ``search_sparse``).

        Raises:
            UltrafineValueError: a column's length differs from the number of vectors, or a payload
                nests more than 64 mappings and sequences, itself included.
        """
    def replace_documents(
        self,
        vectors: MatrixLike,
        /,
        *,
        doc_ids: Sequence[str],
        payloads: Sequence[Mapping[str, object] | None] | None = None,
        ids: Sequence[RecordIdLike | None] | None = None,
        sparse: Sequence[SparseInput | None] | None = None,
    ) -> builtins.list[RecordId]:
        """``upsert`` these records and delete every other record of the documents in ``doc_ids``
        (one per vector), as one write; returns the record ids.

        Use it to store a new version of a document split into several records: ``upsert`` alone
        keeps the old records whose ids are not written again. Searches and a store reopened
        after a crash see the old version or the new one, and on an error nothing changes. To
        remove a document, use ``delete_by_doc_id``.

        Raises:
            UltrafineValueError: as in ``upsert``.
        """
    def upsert_exact(
        self,
        codes: NDArray[np.int16],
        norms_q20: NDArray[np.uint64],
        ids: Sequence[RecordIdLike],
        /,
        *,
        payloads: Sequence[Mapping[str, object] | None] | None = None,
        doc_ids: Sequence[str | None] | None = None,
        sparse: Sequence[SparseInput | None] | None = None,
    ) -> builtins.list[RecordId]:
        """Insert or replace records from exact INT16 codes + Q20.20 norms (as exported by
        ``list_page(with_vectors=True)``); the round trip is bit-identical, scores included.

        Codes must lie in ``[-S_REF, S_REF]`` and ``norms_q20`` below ``2**40`` (``‖x‖ < 2**20``).
        ``sparse`` rows are the stored integer weights (``list_page``'s ``sparse``), never rescaled.

        Raises:
            UltrafineValueError: a code or norm is out of range, a column's length differs from
                the number of rows, or a payload nests too deeply (see ``upsert``).
        """
    def update(
        self,
        id: RecordIdLike,
        /,
        *,
        vector: VectorLike | None = None,
        payload: Mapping[str, object] | None = None,
    ) -> bool:
        """Replace the vector, the payload or both of an existing record; False if missing. Its
        ``doc_id`` and sparse part stay as they are; ``upsert`` replaces the whole record.

        Raises:
            UltrafineValueError: neither is given, or `payload` nests too deeply (see ``upsert``).
        """
    def delete(self, ids: Sequence[RecordIdLike], /) -> int:
        """Delete records by id, ignoring ids that do not exist; returns the number deleted."""
    def purge_expired(self) -> int:
        """Delete every record whose ``expires_at_ms <= now_ms()`` (ordinary deletes in the WAL).

        Expired records are already hidden from search/get/list/count, so this only reclaims
        space; returns the number purged.
        """
    def set_clock(self, *, now_ms: int | None = None) -> None:
        """Freeze the TTL clock at ``now_ms`` (Unix ms), or restore the system clock."""
    def now_ms(self) -> int:
        """The TTL clock's current time in Unix milliseconds."""
    def delete_by_doc_id(self, doc_id: str, /) -> int:
        """Delete all records of a document; returns the number deleted."""
    def delete_by_filter(self, filter: FilterLike, /) -> int:
        """Delete all records matching ``filter``; returns the number deleted."""
    def get(self, id: RecordIdLike, /) -> StoredRecord | None:
        """Fetch one record by id, or None."""
    def get_many(self, ids: Sequence[RecordIdLike], /) -> builtins.list[StoredRecord]:
        """Fetch the existing records among `ids`, in the order of `ids`; missing ones are left out."""
    def search(
        self,
        query: VectorLike,
        /,
        *,
        k: int = 10,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> SearchResult:
        """Top-k with optional filters, exact relative to `INT16` brute force over the
        matching records.

        Hits are ordered by (exact score desc, id asc). ``with_ties=True`` also returns every
        candidate whose exact key equals the k-th hit's (all of them, or up to ``max_results``
        hits in total).

        ``score_threshold`` keeps the hits with ``score >= score_threshold``, decided on the
        exact integers. ``threshold_on_raw=True`` compares ``raw_score`` instead: ``>=`` on cosine
        and dot stores, ``<=`` on L2 stores, where ``raw_score`` is a distance.

        ``with_payload=False`` does not read the payloads: every hit's ``payload`` is ``None``,
        and everything else is the same. To fetch them later for some of the hits, search and
        ``get_many`` on one ``view()``.

        Raises:
            UltrafineValueError: ``max_results`` is given without ``with_ties`` or is not
                ``> k``, or ``score_threshold`` is not finite.
        """
    def search_batch(
        self,
        queries: MatrixLike,
        /,
        *,
        k: int = 10,
        filter: FilterLike | None = None,
        filters: Sequence[FilterLike | None] | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> builtins.list[SearchResult]:
        """`search` for each row of `queries`, with one shared scan; options as in `search`.

        The filter is resolved once per batch (one TTL snapshot). Cosine stores score up to 8
        queries per read of the codes. Every row equals `search` on that query.

        ``filters`` gives each query its own filter (``None``: unfiltered) in place of
        ``filter``: queries with equal filters share one scan, and groups whose filter
        keeps few records run side by side on one thread each.

        Raises:
            UltrafineValueError: as in ``search``, or ``filters`` has another length than
                `queries` or is given together with ``filter``.
        """
    def search_mmr(
        self,
        query: VectorLike,
        /,
        *,
        k: int = 10,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_payload: bool = True,
    ) -> SearchResult:
        """Maximal-marginal-relevance search on a cosine store.

        The candidates are the hits ``search`` returns for ``k=max(fetch_k, k)`` and the same
        options; MMR picks `k` of them. ``score_threshold`` and ``dedup_by_doc_id`` therefore
        apply before the re-rank.

        Relevance and redundancy are both cosine.

        Raises:
            UltrafineValueError: the store's metric is not ``cosine``, ``lambda_mult`` is not in
                ``[0, 1]``, or ``score_threshold`` is not finite.
        """
    def view(self) -> StoreView:
        """The store as it is now, for several reads that must agree with each other::

            with store.view() as view:
                dense = view.search(query, k=100, with_payload=False).hits
                sparse = view.search_sparse(terms, k=100, with_payload=False).hits
                fused = rrf_fuse([[h["id"] for h in dense], [h["id"] for h in sparse]], limit=10)
                records = view.get_many([f["id"] for f in fused])

        Use ``with store.view() as view:``, or call ``close()``. Across a compaction an open view
        keeps the old index in memory, up to a second copy of the store.
        """
    def clear(self) -> None:
        """Remove all records."""
    def compact(self) -> None:
        """Rebuild storage, dropping tombstones; ordered by ``cluster_key`` when one is set.

        Raises:
            OSError: a file could not be written. The store stays usable, unless the failure came
                while switching ``manifest.json``.
        """
    def cluster_by(self, field: str | None, /) -> None:
        """Set the cluster key to `field` and compact, or with ``None`` clear it.

        Every later compaction (``compact`` and tombstone-ratio auto-compaction) orders records
        by the key of `field`: keywords by UTF-8 bytes, numbers and datetimes numerically,
        ``False < True``; records with a missing, null, array or other-typed value last; ties
        keep their previous order. A filter on `field` then scans contiguous rows. Search
        results, ``state_hash`` and filter counts are unchanged; list cursors taken before
        are invalidated. Stored in ``manifest.json`` like ``set_metadata``. While `field` has
        no payload index, compactions keep the current order.

        Raises:
            UltrafineValueError: `field` has no payload index.
        """
    @property
    def cluster_key(self) -> str | None:
        """The payload field compaction orders records by, or ``None``."""
    def save(self, path: str | os.PathLike[str], /) -> None:
        """Write the store to the directory `path`, created if missing. For the store's own
        directory this is ``checkpoint()``.

        A store already in `path` is replaced, whatever it holds; other files there are kept.
        ``backup`` refuses a directory that is not empty.

        Raises:
            StoreLockedError: another handle has `path` open.
            CorruptIndexError, UnsupportedFormatError: `path` holds a store that this build does
                not read.
        """
    def snapshot(self, path: str | os.PathLike[str], /) -> None:
        """As ``save`` to another directory, but other threads can write to the store meanwhile.

        A store already in `path` is replaced, as by ``save``.

        Raises:
            UltrafineValueError: `path` is the store's own directory.
            StoreLockedError, CorruptIndexError, UnsupportedFormatError: as for ``save``.
        """
    def backup(self, path: str | os.PathLike[str], /) -> int:
        """Live backup into a new or empty directory: hard-link the current generation and copy
        the WAL up to this handle's ``last_seq`` (returned). On ``open_readonly(dir, at_seq=N)``
        it backs up the state at N.

        Raises:
            UltrafineValueError: the store has no WAL directory (use ``snapshot``), or `path` is
                not empty (a ``.lock`` file aside).
            StoreLockedError: another handle has `path` open.
        """
    def patch_payload(self, id: RecordIdLike, patch: Mapping[str, object], /) -> bool:
        """Merge `patch` into a record's payload; False if the record is missing. Each key is set,
        ``None`` included; where both sides hold a mapping, those are merged the same way.

        Raises:
            UltrafineValueError: `patch` or the merged payload nests too deeply (see ``upsert``).
        """
    def create_payload_index(self, field: str, kind: PayloadIndexKind, /) -> None:
        """Create the payload index on `field`, or rebuild it. A dotted `field` reaches into nested
        mappings. A ``durability="wal"`` store writes a checkpoint to record it.

        Raises:
            UltrafineValueError: `field` is empty.
        """
    def drop_payload_index(self, field: str, /) -> bool:
        """Drop the payload index on `field`; False if none existed."""
    def list_payload_indexes(self) -> dict[str, PayloadIndexKind]:
        """Map of indexed field name to index kind."""
    def count(self, *, filter: FilterLike | None = None) -> int:
        """Count records, optionally restricted by a filter."""
    @property
    def sparse_scale(self) -> int | None:
        """Float → integer sparse weight scale, fixed per collection once persisted."""
    def search_sparse(
        self,
        query: SparseInput,
        /,
        *,
        k: int = 10,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> SparseSearchResult:
        """Exact sparse top-k by integer dot product; only records scoring > 0 are returned,
        ordered by (score desc, id asc). Equal to brute force. ``with_ties`` / ``max_results`` as
        in ``search``; the count of k-th-score ties left out is ``stats["ties_beyond_k"]``.

        Raises:
            UltrafineValueError: a weight is negative or does not fit the store's scale (see
                ``SparseInput``), or ``max_results`` as in ``search``.
        """
    def search_hybrid(
        self,
        query: VectorLike,
        sparse: SparseInput,
        /,
        *,
        k: int = 10,
        w_dense: int = 1,
        w_sparse: int = 1,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> HybridSearchResult:
        """Exact linear hybrid top-k (cosine stores), ranked by
        ``w_dense * cos + w_sparse * sparse`` over every candidate (not a fusion of two truncated
        lists), ties by id. ``w_dense`` / ``w_sparse`` are integers in ``0..2**32`` over the
        presented scores: ``cos`` in ``[-1, 1]``, ``sparse`` the integer ``search_sparse`` score.
        Options as in ``search``, without ``score_threshold``, ``threshold_on_raw`` and
        ``dedup_by_doc_id``.

        Raises:
            UltrafineValueError: the store's metric is not ``cosine``, or as in ``search_sparse``.
        """
    def get_sparse(self, id: RecordIdLike, /) -> SparseRow | None:
        """The stored sparse part of a visible record, or ``None``."""
    def state_hash(self, *, now_ms: int | None = None) -> bytes:
        """32-byte BLAKE3 fingerprint of the logical live state.

        Equal iff two stores hold the same visible records (id, doc_id, exact vector, norm,
        sparse part, payload), regardless of upsert order, deletes, ``compact()``, checkpoints, reopen or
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
        and every 64 KiB block of every generation file against ``checksums.bin``. Damage is
        reported, not raised. Only flushed WAL frames are seen.

        Damage to the last synced writes cannot be told from a crash when nothing was written
        after their sync: it is reported as ``wal_torn_tail``, with ``ok`` true.

        Raises:
            StoreClosedError: the store is closed; use ``verify_dir``.
            UltrafineValueError: the store has no directory.
        """
    def scrub(
        self, *, cursor: ScrubCursor | None = None, max_bytes: int = 67108864
    ) -> ScrubProgress:
        """Re-hash up to ``max_bytes`` (default 64 MiB, at least one block) of Main and its delta
        chunks.

        Resume with ``cursor=progress["next"]`` until it is ``None``; each call holds the
        read lock only for its own budget.

        Raises:
            StoreClosedError: the store is closed.
            CorruptIndexError: ``checksums.bin`` itself is damaged or missing.
            UltrafineValueError: the store has no directory.
        """
    @staticmethod
    def verify_dir(path: str | os.PathLike[str], /) -> VerifyReport:
        """Like ``verify()`` without opening the store (works on stores too damaged to open).

        Damage to the last synced writes reads as a torn tail here too.

        Raises:
            FileNotFoundError: `path` holds no store.
            StoreLockedError: a writer has `path` open.
            UnsupportedFormatError: this build does not read the on-disk format version of the store.
        """
    def checkpoint(self) -> None:
        """Write a checkpoint and truncate the WAL.

        Raises:
            OSError: as for ``compact``.
            UltrafineValueError: a payload of 4 GiB or more in a ``durability="manual"`` store.
                The message names its record; replace or delete it and call again.
        """
    def flush(self) -> None:
        """Flush pending WAL writes to disk."""
    def close(self) -> None:
        """Sync the WAL and release the directory lock. Idempotent.

        If the final sync fails the store is poisoned and closed anyway; the sync is never
        retried. Reopen the store to recover what reached disk.

        Afterwards writes raise ``StoreClosedError``, and so do ``verify``,
        ``scrub`` and ``backup``. Searches and other reads, ``snapshot`` and ``save`` to another
        directory keep working.

        Raises:
            OSError: the final sync failed.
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
    def set_metadata(self, metadata: Mapping[str, str], /) -> None:
        """Replace all user metadata (<=64 keys, keys 1..=128 bytes, values <=4096 bytes).

        A directory store persists it before returning.

        Raises:
            UltrafineValueError: a limit is exceeded or a key is empty.
        """
    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
        /,
    ) -> Literal[False]: ...
    def info(self) -> StoreInfo:
        """Brief store summary."""
    def __len__(self) -> int: ...
    def __repr__(self) -> str:
        """``VerifiedStore('name', path=..., count=..., dim=..., metric=..., mmap=...)``; appends
        ``read_only=True`` / ``closed=True`` when set. Strings use Python ``repr()`` quoting."""
    @property
    def dim(self) -> int | None:
        """Vector dimension; ``None`` until given or set by the first upsert."""
    @property
    def metric(self) -> Metric:
        """Similarity metric, fixed at creation."""
    @property
    def is_mmap_backed(self) -> bool:
        """True if the exact INT16 rows are read from a memory-mapped file."""
    @property
    def gen_id(self) -> int:
        """Number of the checkpointed Main generation; ``0`` before the first checkpoint."""
    @property
    def last_seq(self) -> int:
        """Sequence number of the last WAL frame written or replayed; ``0`` without a WAL."""
    @property
    def is_payload_disk_backed(self) -> bool:
        """True if payloads are read from the generation's payload file, not held in memory."""
    def list(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int | None = None,
    ) -> builtins.list[StoredRecord]:
        """The records matching ``filter`` (all if ``None``) in slot order, at most ``limit``."""
    @overload
    def list_page(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int = 1000,
        cursor: ListCursor | None = None,
        with_vectors: Literal[False] = False,
    ) -> ListPage:
        """One page of records in slot order; pass the returned ``next`` as ``cursor``.

        Each page costs O(limit), not O(n). Records unchanged during the walk appear exactly
        once; a record re-upserted mid-walk may appear again (it moves to a later slot).
        ``compact()``, ``clear()`` or reopening invalidates cursors.

        Raises:
            UltrafineValueError: ``cursor`` is stale or ``limit`` is ``0``.

        Example::

            cursor = None
            while True:
                page = store.list_page(limit=4096, cursor=cursor, with_vectors=True)
                ...
                if (cursor := page["next"]) is None:
                    break
        """
    @overload
    def list_page(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int = 1000,
        cursor: ListCursor | None = None,
        with_vectors: Literal[True],
    ) -> ListPageWithVectors: ...
    @overload
    def list_page(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int = 1000,
        cursor: ListCursor | None = None,
        with_vectors: bool,
    ) -> ListPage | ListPageWithVectors: ...

@final
class StoreView:
    """One version of a ``VerifiedStore``, read-only: from ``VerifiedStore.view()``.

    Every call sees the same records, at the same time for ``expires_at_ms``, whatever is written,
    compacted or cleared in the store meanwhile. The searches of a view agree with each other and
    with ``get_many``.

    Writers do not wait for a view. While it is open they copy the parts of the store they change,
    and a compaction leaves the view the only owner of the old index, so a long-lived view can
    hold as much memory as the store itself. Use ``with``, or call ``close()``.

    A filter on a key without a payload index builds that index in the view only. A view stays
    readable after the store is closed.

    Raises:
        StoreClosedError: any read after ``close()`` of the view.
        StorePoisonedError: any read after a write of the store failed.
        TypeError, UltrafineValueError, CorruptIndexError, OSError: as for ``VerifiedStore``.
    """
    def get(self, id: RecordIdLike, /) -> StoredRecord | None:
        """As ``VerifiedStore.get``."""
    def get_many(self, ids: Sequence[RecordIdLike], /) -> builtins.list[StoredRecord]:
        """As ``VerifiedStore.get_many``."""
    def list(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int | None = None,
    ) -> builtins.list[StoredRecord]:
        """As ``VerifiedStore.list``."""
    @overload
    def list_page(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int = 1000,
        cursor: ListCursor | None = None,
        with_vectors: Literal[False] = False,
    ) -> ListPage:
        """As ``VerifiedStore.list_page``. A cursor stays valid for the life of the view."""
    @overload
    def list_page(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int = 1000,
        cursor: ListCursor | None = None,
        with_vectors: Literal[True],
    ) -> ListPageWithVectors: ...
    @overload
    def list_page(
        self,
        *,
        filter: FilterLike | None = None,
        limit: int = 1000,
        cursor: ListCursor | None = None,
        with_vectors: bool,
    ) -> ListPage | ListPageWithVectors: ...
    def count(self, *, filter: FilterLike | None = None) -> int:
        """As ``VerifiedStore.count``."""
    def get_sparse(self, id: RecordIdLike, /) -> SparseRow | None:
        """As ``VerifiedStore.get_sparse``."""
    def state_hash(self, *, now_ms: int | None = None) -> bytes:
        """As ``VerifiedStore.state_hash``; ``now_ms`` defaults to the view's time."""
    def search(
        self,
        query: VectorLike,
        /,
        *,
        k: int = 10,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> SearchResult:
        """As ``VerifiedStore.search``."""
    def search_batch(
        self,
        queries: MatrixLike,
        /,
        *,
        k: int = 10,
        filter: FilterLike | None = None,
        filters: Sequence[FilterLike | None] | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> builtins.list[SearchResult]:
        """As ``VerifiedStore.search_batch``."""
    def search_mmr(
        self,
        query: VectorLike,
        /,
        *,
        k: int = 10,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
        threshold_on_raw: bool = False,
        dedup_by_doc_id: bool = False,
        threads: int | None = None,
        with_payload: bool = True,
    ) -> SearchResult:
        """As ``VerifiedStore.search_mmr``."""
    def search_sparse(
        self,
        query: SparseInput,
        /,
        *,
        k: int = 10,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> SparseSearchResult:
        """As ``VerifiedStore.search_sparse``."""
    def search_hybrid(
        self,
        query: VectorLike,
        sparse: SparseInput,
        /,
        *,
        k: int = 10,
        w_dense: int = 1,
        w_sparse: int = 1,
        filter: FilterLike | None = None,
        allowed_ids: Sequence[RecordIdLike] | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
        threads: int | None = None,
        with_ties: bool = False,
        max_results: int | None = None,
        with_payload: bool = True,
    ) -> HybridSearchResult:
        """As ``VerifiedStore.search_hybrid``."""
    def now_ms(self) -> int:
        """The TTL clock's time when the view was taken, in Unix milliseconds."""
    @property
    def dim(self) -> int | None:
        """Dimension of the vectors, or ``None`` if the store had none yet."""
    @property
    def metric(self) -> Metric:
        """The store's metric."""
    @property
    def last_seq(self) -> int:
        """``VerifiedStore.last_seq`` when the view was taken."""
    def close(self) -> None:
        """Release the version. Idempotent; a search in progress in another thread finishes."""
    @property
    def closed(self) -> bool:
        """True after ``close()``."""
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def __enter__(self) -> StoreView: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
        /,
    ) -> Literal[False]: ...

def _restore_certificate(fields: tuple[object, ...], /) -> SearchCertificate:
    """The ``SearchCertificate`` with these pickled `fields`."""

def _close_open_stores() -> None:
    """Close every store this process still has open (registered with ``atexit``)."""

def set_fsync_enabled(enabled: bool, /) -> None:
    """Enable (default) or disable every fsync / fdatasync barrier, process-wide.

    Disabled, nothing is synced: not WAL appends, checkpoints, index / payload / manifest
    writes or directories (stronger than ``fsync_policy="none"``, which still syncs on
    checkpoint). Files stay crash-consistent (checksums, atomic renames) but not crash-durable:
    an OS crash or power loss can lose recent writes. For test suites and throwaway runs.
    """

def fsync_enabled() -> bool:
    """Whether durability barriers are currently issued."""

def record_id_from_name(name: str, /) -> RecordId:
    """The record id of any string: its version 5 UUID under a fixed ultrafine-vec namespace.

    The store does not keep `name`. 122 bits of a SHA-1 digest: two names collide by chance with
    probability about ``n**2 / 2**123`` among ``n`` names, but someone who chooses the names can
    construct a collision.
    """

def rrf_fuse(
    lists: Sequence[Sequence[RecordIdLike]],
    /,
    *,
    k: int = 60,
    weights: Sequence[int] | None = None,
    limit: int | None = None,
) -> list[FusedHit]:
    """Exact weighted Reciprocal Rank Fusion: ``sum_m w_m / (k + rank_m)`` over the lists
    holding each id, compared by exact integer cross-multiplication, ties by id. The result is
    independent of the order of ``lists``.

    Raises:
        UltrafineValueError: an id repeats within a list, ``k`` is ``0``, ``weights`` has another
            length than ``lists``, or the inputs could overflow the exact comparison (e.g. many
            long lists).
    """
