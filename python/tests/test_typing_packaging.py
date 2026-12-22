"""PEP 561 packaging checks: py.typed + _native.pyi ship and parse cleanly."""

from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path

import ultrafine_vec

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_DIR = Path(__file__).resolve().parent.parent
PKG_DIR = PY_DIR / "ultrafine_vec"
STUB = PKG_DIR / "_native.pyi"


def test_version_matches_pyproject_and_metadata() -> None:
    pyproject_text = (PY_DIR / "pyproject.toml").read_text()
    assert re.search(r'^dynamic\s*=\s*\[\s*"version"\s*\]', pyproject_text, re.M) is not None
    cargo_text = (REPO_ROOT / "Cargo.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', cargo_text, re.M)
    assert m is not None
    declared = m.group(1)
    assert ultrafine_vec.__version__ == declared
    assert ultrafine_vec.__version__ == importlib.metadata.version("ultrafine-vec")
    assert "__version__" in ultrafine_vec.__all__
    for name in ultrafine_vec.__all__:
        assert hasattr(ultrafine_vec, name)


def test_marker_and_stub_in_source_tree() -> None:
    assert (PKG_DIR / "py.typed").is_file()
    assert (PKG_DIR / "py.typed").read_text() == ""
    assert STUB.is_file()


def test_every_public_type_is_importable_at_runtime() -> None:
    from ultrafine_vec import types

    assert set(types.__all__) <= set(ultrafine_vec.__all__)
    for name in types.__all__:
        assert getattr(ultrafine_vec, name) is getattr(types, name)
