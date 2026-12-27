"""PEP 561 packaging checks: py.typed + _native.pyi ship and parse cleanly."""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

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
    declared = m.group(1).replace("-rc.", "rc")  # a candidate: Cargo `X.Y.Z-rc.N`, PyPI `X.Y.ZrcN`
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


def test_the_engine_is_not_public() -> None:
    for name in ("VerifiedIndex", "SearchTimings", "UltrafineIndexError"):
        assert name not in ultrafine_vec.__all__ and not hasattr(ultrafine_vec, name)


def test_runtime_docs_equal_the_stub() -> None:
    """Every public class, method, property, exception and function shows its stub docstring in
    `help()`. CPython's `tp_new` slot carries no docstring of its own, so `VerifiedStore.__doc__`
    combines the class and `__new__` docstrings."""
    checked = 0
    documented: set[str] = set()

    def check(node: ast.ClassDef | ast.FunctionDef, obj: object, where: str) -> None:
        nonlocal checked
        # The first overload carries the docstring of all of them.
        if where in documented and ast.get_docstring(node) is None:
            return
        documented.add(where)
        assert ast.get_docstring(node), f"{where} has no docstring in the stub"
        assert inspect.getdoc(obj) == ast.get_docstring(node), where
        checked += 1

    native_classes = {"SearchCertificate", "StoreView", "VerifiedStore"}
    exception_classes = {
        "UltrafineError",
        "UltrafineValueError",
        "StoreLockedError",
        "StoreClosedError",
        "StorePoisonedError",
        "ReadOnlyStoreError",
        "CorruptIndexError",
        "UnsupportedFormatError",
    }
    for node in ast.parse(STUB.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name in native_classes:
            cls = getattr(ultrafine_vec._native, node.name)
            new_nodes = [
                m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "__new__"
            ]
            if new_nodes:
                cls_doc = ast.get_docstring(node)
                new_doc = ast.get_docstring(new_nodes[0])
                assert cls_doc, f"{node.name} has no docstring in the stub"
                assert new_doc, f"{node.name}.__new__ has no docstring in the stub"
                assert inspect.getdoc(cls) == f"{cls_doc}\n\n{new_doc}", f"{node.name}.__new__"
                checked += 2
            else:
                check(node, cls, node.name)
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and not member.name.startswith("__"):
                    check(member, getattr(cls, member.name), f"{node.name}.{member.name}")
        elif isinstance(node, ast.ClassDef) and node.name in exception_classes:
            check(node, getattr(ultrafine_vec._native, node.name), node.name)
        elif isinstance(node, ast.FunctionDef):
            check(node, getattr(ultrafine_vec._native, node.name), node.name)
    assert checked > 90


TYPING_TESTS = PY_DIR / "typing_tests"


def _lines_with_errors(checker: str, file: str) -> set[int]:
    """The lines of ``typing_tests/<file>`` where `checker`, at its strict setting, reports an
    error."""
    bin_dir = Path(sys.executable).parent
    path = str(TYPING_TESTS / file)
    commands = {
        "mypy": ["mypy", "--config-file", str(PY_DIR / "pyproject.toml"), path],
        "basedpyright": ["basedpyright", "--project", str(TYPING_TESTS), "--pythonpath", sys.executable,
                         "--outputjson"],
        "ty": ["ty", "check", "--python", sys.prefix, "--extra-search-path", str(PY_DIR),
               "--output-format", "concise", path],
        "pyrefly": ["pyrefly", "check", "--preset", "strict", "--python-interpreter-path",
                    sys.executable, "--search-path", str(PY_DIR), "--output-format", "min-text",
                    path],
    }
    command = commands[checker]
    out = subprocess.run(
        [str(bin_dir / command[0]), *command[1:]],
        cwd=TYPING_TESTS,
        env={**os.environ, "PYTHONPATH": str(PY_DIR)},
        capture_output=True,
        text=True,
    )
    # 0: no errors, 1: errors found; anything else means that the checker did not run.
    assert out.returncode in (0, 1), out.stdout + out.stderr
    if checker == "basedpyright":
        report = json.loads(out.stdout)
        assert report["summary"]["filesAnalyzed"] == 2
        return {
            d["range"]["start"]["line"] + 1
            for d in report["generalDiagnostics"]
            if d["severity"] == "error" and Path(d["file"]).name == file
        }
    found = {int(n) for n in re.findall(rf"{re.escape(file)}:(\d+)", out.stdout)}
    assert bool(found) == bool(out.returncode), out.stdout + out.stderr
    return found


@pytest.mark.parametrize("checker", ["mypy", "basedpyright", "ty", "pyrefly"])
def test_type_checkers_agree_on_the_public_api(checker: str) -> None:
    """Each checker accepts every line of ``accepted.py`` and refuses every statement of
    ``rejected.py`` below its marker line."""
    assert _lines_with_errors(checker, "accepted.py") == set()
    lines = (TYPING_TESTS / "rejected.py").read_text().splitlines()
    start = lines.index("# Every line below is a type error.") + 1
    wrong = {n for n, line in enumerate(lines, 1) if n > start and line.strip()}
    assert len(wrong) > 20
    assert _lines_with_errors(checker, "rejected.py") == wrong
