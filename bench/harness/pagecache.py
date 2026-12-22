"""Page-cache state of an engine's files: read them in, and count resident pages with `mincore`
over a read-only shared mapping (which faults nothing in itself)."""

from __future__ import annotations

import ctypes
import mmap
import os
from pathlib import Path

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def files(path: Path) -> list[Path]:
    """The non-empty regular files at or under `path`."""
    found = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return sorted(p for p in found if p.stat().st_size > 0)


def warm(path: Path) -> None:
    """Read every file at or under `path` once."""
    buf = bytearray(8 << 20)
    for p in files(path):
        with p.open("rb", buffering=0) as f:
            while f.readinto(buf):
                pass


def _resident_pages(p: Path) -> tuple[int, int]:
    size = p.stat().st_size
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vec = ctypes.create_string_buffer(pages)
    fd = os.open(p, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    finally:
        os.close(fd)
    if addr == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), f"mmap {p}")
    try:
        if _libc.mincore(addr, size, vec) != 0:
            raise OSError(ctypes.get_errno(), f"mincore {p}")
    finally:
        _libc.munmap(addr, size)
    return sum(b & 1 for b in vec.raw), pages


def resident_pct(path: Path) -> float:
    """Percent of the pages of the files at or under `path` that are in the page cache."""
    counts = [_resident_pages(p) for p in files(path)]
    total = sum(n for _, n in counts)
    return 100.0 * sum(r for r, _ in counts) / total if total else 100.0
