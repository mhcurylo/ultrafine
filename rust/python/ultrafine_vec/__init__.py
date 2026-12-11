"""ultrafine_vec: Certified INT16-reference exact Top-k INT8 vector retrieval engine.

Backed by a machine-checked zero-axiom Lean 4 proof kernel (`Ultrafine.TopKGuardrail`)
and SIMD Rust (`INT8-block32-asym` + 1-scalar integer `L2` residual bounds + `mmap` exact fallback).
"""

from ._native import BLOCK_SIZE, S_REF, SearchCertificate, VerifiedIndex, VerifiedStore
from .rag import RetrievedDocument, UltrafineRAGStore

__all__ = [
    "BLOCK_SIZE",
    "S_REF",
    "SearchCertificate",
    "VerifiedIndex",
    "VerifiedStore",
    "RetrievedDocument",
    "UltrafineRAGStore",
]
