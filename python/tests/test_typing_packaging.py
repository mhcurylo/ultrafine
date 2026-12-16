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


def test_stub_covers_native_module() -> None:
    import ast

    from ultrafine_vec import _native

    tree = ast.parse(STUB.read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    for cls_name in ("SearchCertificate", "VerifiedIndex", "VerifiedStore"):
        native_cls = getattr(_native, cls_name)
        stub_members = {
            n.name for n in classes[cls_name].body if isinstance(n, ast.FunctionDef)
        }
        public = {m for m in dir(native_cls) if not m.startswith("_")}
        assert public <= stub_members, (cls_name, public - stub_members)
    assigned = {
        n.target.id for n in tree.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    }
    assert {"BLOCK_SIZE", "S_REF"} <= assigned
