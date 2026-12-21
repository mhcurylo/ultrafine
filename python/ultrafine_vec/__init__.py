"""ultrafine_vec: top-k vector retrieval over INT8 codes, exact relative to `INT16` brute force.

Codes are `INT8-block32-asym` with one integer `L2` residual bound per vector; exact `INT16` rows
(in memory or mmap) rescore the candidates the bounds cannot separate. The bounds and the top-k
trichotomy are proved in zero-axiom Lean 4 (`lean/Ultrafine/Guard/TopK.lean`), and the Rust engine
is differentially tested against that model (`ultrafine-guard`).
"""

from importlib.metadata import PackageNotFoundError, version as _dist_version

from ._native import (
    BLOCK_SIZE,
    S_REF,
    CorruptIndexError,
    HybridSearchResult,
    SearchCertificate,
    SearchResult,
    SparseSearchResult,
    ReadOnlyStoreError,
    StoreClosedError,
    StorePoisonedError,
    StoreLockedError,
    UltrafineError,
    UltrafineIndexError,
    UltrafineValueError,
    VerifiedIndex,
    VerifiedStore,
    fsync_enabled,
    rrf_fuse,
    set_fsync_enabled,
)
from .texts import store_from_texts

try:
    __version__: str = _dist_version("ultrafine-vec")
except PackageNotFoundError:  # pragma: no cover - source tree without installed metadata
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "BLOCK_SIZE",
    "S_REF",
    "SearchCertificate",
    "SearchResult",
    "SparseSearchResult",
    "HybridSearchResult",
    "VerifiedIndex",
    "VerifiedStore",
    "fsync_enabled",
    "rrf_fuse",
    "set_fsync_enabled",
    "store_from_texts",
    "UltrafineError",
    "UltrafineValueError",
    "UltrafineIndexError",
    "ReadOnlyStoreError",
    "StoreClosedError",
    "StorePoisonedError",
    "StoreLockedError",
    "CorruptIndexError",
]
