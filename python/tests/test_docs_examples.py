"""The Python examples of the docs run as they are written."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("doc", ["PYTHON_LIBRARY.md", "README.md", "python/README.md"])
def test_python_blocks_run_in_order(
    doc: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = (REPO_ROOT / doc).read_text(encoding="utf-8")
    blocks = list(re.finditer(r"^```python\n(.*?)^```$", text, re.M | re.S))
    assert blocks
    monkeypatch.chdir(tmp_path)
    names: dict[str, object] = {"__name__": "docs"}
    for m in blocks:
        # Padded, so that a traceback has the line numbers of the file.
        source = "\n" * (text.count("\n", 0, m.start(1))) + m.group(1)
        exec(compile(source, doc, "exec"), names)
