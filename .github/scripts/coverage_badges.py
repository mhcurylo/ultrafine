"""Write shields.io endpoint JSON for the Rust and Python coverage badges.

usage: coverage_badges.py COVERAGE_DIR OUT_DIR
       coverage_badges.py --running OUT_DIR

COVERAGE_DIR holds what `cargo xtask verify --coverage` leaves in target/coverage/ (it may be
missing or empty). Per suite, `<suite>.state` decides the badge:
  missing  -> grey "not run" (an earlier verify stage failed)
  failed   -> red "failed" (the suite started but its tests or build failed)
  below    -> red "<pct> (<99%)"
  pass     -> green "<pct>"
Rust shows line coverage from rust.json (llvm-cov summary) rounded to 2 decimals as llvm-cov
prints it, except that a value under the gate is truncated so it never displays as 99.00.
Python shows coverage.py's own total (python.total).
"""

import json
import math
import sys
from pathlib import Path

GATE = 99.0
LABELS = {"rust": "rust coverage", "python": "python coverage"}
UNITS = {"rust": "lines", "python": "stmt+branch"}


def badge(label: str, message: str, color: str) -> dict[str, object]:
    return {"schemaVersion": 1, "label": label, "message": message, "color": color}


def percent(cov: Path, suite: str) -> str:
    if suite == "rust":
        data = json.loads((cov / "rust.json").read_text())
        pct = float(data["data"][0]["totals"]["lines"]["percent"])
        shown = round(pct, 2)
        if pct < GATE <= shown:
            shown = math.floor(pct * 100) / 100
        return f"{shown:.2f}%"
    return f"{(cov / 'python.total').read_text().strip()}%"


def suite_badge(cov: Path, suite: str) -> dict[str, object]:
    label = LABELS[suite]
    state_file = cov / f"{suite}.state"
    if not state_file.is_file():
        return badge(label, "not run", "lightgrey")
    state = state_file.read_text().strip()
    if state == "pass":
        return badge(label, f"{percent(cov, suite)} {UNITS[suite]}", "brightgreen")
    if state == "below":
        return badge(label, f"{percent(cov, suite)} {UNITS[suite]} (<{GATE:g}%)", "red")
    return badge(label, "failed", "red")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for suite, label in LABELS.items():
        if argv[1] == "--running":
            doc = badge(label, "running", "yellow")
        else:
            doc = suite_badge(Path(argv[1]), suite)
        (out / f"{suite}.json").write_text(json.dumps(doc) + "\n")
        print(f"{suite}: {doc['message']} ({doc['color']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
