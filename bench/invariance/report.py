"""JSON and Markdown rendering. No timing columns."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from .grade import Cell

# P1t: 1 vs 4 search threads. P1q: Q=1 vs one Q=256 batch call.
PERTURBATIONS = ("P0", "P1t", "P1q", "P2", "P3pre", "P3post", "P4")


def to_json(meta: Mapping[str, Any], cells: Sequence[Cell]) -> str:
    return json.dumps({"meta": dict(meta), "cells": [asdict(c) for c in cells]}, indent=2, sort_keys=True)


def _fmt(c: Cell | None) -> str:
    if c is None:
        return "—"
    if c.na is not None:
        return "N/A"
    assert c.set_k is not None and c.ord_k is not None
    s = f"{c.set_k:.4f} / {c.ord_k:.4f}"
    return s if c.state_hash_eq is None else f"{s} / {'same hash' if c.state_hash_eq else 'hash differs'}"


def to_markdown(meta: Mapping[str, Any], cells: Sequence[Cell], footer: Sequence[str] = ()) -> str:
    k = meta["k"]
    engines = list(dict.fromkeys(c.engine for c in cells))
    by = {(c.engine, c.perturbation): c for c in cells}
    head = ", ".join(f"{key}={meta[key]}" for key in sorted(meta))
    lines = [
        f"Self-agreement, `self_set@{k}` / `self_ord@{k}` / state_hash (`same hash` or "
        f"`hash differs`; no entry: not compared). {head}",
        "",
        "| engine | " + " | ".join(PERTURBATIONS) + " |",
        "|---|" + "---|" * len(PERTURBATIONS),
    ]
    for e in engines:
        lines.append(f"| {e} | " + " | ".join(_fmt(by.get((e, p))) for p in PERTURBATIONS) + " |")
    notes = [f"- {c.engine} {c.perturbation}: N/A, {c.na}" for c in cells if c.na is not None]
    return "\n".join([*lines, "", *notes, *(f"- {f}" for f in footer)]) + "\n"
