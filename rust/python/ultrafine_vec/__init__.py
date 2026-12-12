"""ultrafine_vec: Certified INT16-reference exact Top-k INT8 vector retrieval engine.

Backed by a machine-checked zero-axiom Lean 4 proof kernel (`Ultrafine.TopKGuardrail`)
and SIMD Rust (`INT8-block32-asym` + 1-scalar integer `L2` residual bounds + `mmap` exact fallback).
"""

from importlib.metadata import PackageNotFoundError, version as _dist_version

from ._native import (
    BLOCK_SIZE,
    S_REF,
    CorruptIndexError,
    SearchCertificate,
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
from .rag import RetrievedDocument, UltrafineRAGStore

try:
    __version__: str = _dist_version("ultrafine-vec")
except PackageNotFoundError:  # pragma: no cover - source tree without installed metadata
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "BLOCK_SIZE",
    "S_REF",
    "SearchCertificate",
    "VerifiedIndex",
    "VerifiedStore",
    "fsync_enabled",
    "rrf_fuse",
    "set_fsync_enabled",
    "UltrafineError",
    "UltrafineValueError",
    "UltrafineIndexError",
    "ReadOnlyStoreError",
    "StoreClosedError",
    "StorePoisonedError",
    "StoreLockedError",
    "CorruptIndexError",
    "RetrievedDocument",
    "UltrafineRAGStore",
]
