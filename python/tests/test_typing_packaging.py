"""PEP 561 packaging checks: py.typed + _native.pyi ship and parse cleanly."""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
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


def test_runtime_docs_equal_the_stub() -> None:
    """Every public class, method, property and function shows its stub docstring in `help()`."""
    checked = 0

    def check(node: ast.ClassDef | ast.FunctionDef, obj: object, where: str) -> None:
        nonlocal checked
        assert ast.get_docstring(node), f"{where} has no docstring in the stub"
        assert inspect.getdoc(obj) == ast.get_docstring(node), where
        checked += 1

    # Built at runtime: exceptions and NamedTuples carry their own short docstrings.
    native_classes = {"SearchCertificate", "VerifiedIndex", "VerifiedStore"}
    for node in ast.parse(STUB.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name in native_classes:
            cls = getattr(ultrafine_vec, node.name)
            check(node, cls, node.name)
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and not member.name.startswith("__"):
                    check(member, getattr(cls, member.name), f"{node.name}.{member.name}")
        elif isinstance(node, ast.FunctionDef):
            check(node, getattr(ultrafine_vec._native, node.name), node.name)
    assert checked > 80
