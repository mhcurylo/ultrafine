#!/usr/bin/env python3
"""Render benchmark run directories (JSON) as one lossless Markdown report. `--anonymize all` (or
`target`) replaces engine and machine names for a blind review and writes the names to `--key`.

Run selection: the run with the latest timestamp, plus every other found run with the same ultrafine
commit and version (`manifest.json`); `--commit PREFIX` starts from the latest run of that commit
instead; `--all` takes every found run.

Refuses runs from more than one commit, dirty trees, or files without a recorded commit; with
`--allow-mixed` it renders them under a MIXED/DIRTY RUNS banner and tags their rows `(!)`.

Timing tables (Pareto, head-to-head, batch, filtered, filter cliff) are split by workload track
and core budget (`harness.capabilities`): one table per (track, requested cores), with an Active
Cores column (`observed_cores_mean`). Rows without a `track` field (archived runs) get one from
their `threads` label, block size and callers. Also refused, unless `--allow-mixed` (TRACK
VIOLATIONS banner): a table mixing tracks or budgets, an `nt_q1` row of an engine without
intra-query parallelism, a row in no track, and a row over its core budget (`observed_cores_mean`
above `budget_cap`; server rows exempt), and an unfiltered row of one-thread callers that ran one
after another (below `callers_floor`). Any other row under its budget is the engine's choice and is
not refused. `observed_cores_peak` is not used: in runs up to 0.3.2 it reads far above the host's
core count on `nt_concurrent` rows."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.capabilities import CAPS, TRACKS, budget_cap, callers_floor, family_of, legacy_track

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1
)}

# (canonical family name, pattern); `Anonymizer.engine` anchors each so that `_` ends a name (`faiss_mmap`).
COMPETITOR_FAMILIES = [
    ("FAISS", r"faiss"),
    ("Qdrant", r"qdrant(?:\s+\d+(?:\.\d+)*)?"),
    ("PDX", r"pdx"),
    ("USearch", r"usearch"),
    ("pgvector", r"pgvector"),
    ("LanceDB", r"lancedb"),
    ("Chroma", r"chroma(?:db)?(?:\s+\d+(?:\.\d+)*)?"),
    ("sqlite-vec", r"sqlite-vec"),
    ("rig-core", r"rig-core"),
    ("zvec", r"zvec(?:\s+\d+(?:\.\d+)*)?"),
]


def discover_runs(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()

    def is_run_dir(p: Path) -> bool:
        if not p.is_dir():
            return False
        if (p / "machine.txt").is_file() or (p / "manifest.json").is_file():
            return True
        return any(
            c.is_dir() and re.fullmatch(r"t\d+", c.name) and any(c.glob("*.json"))
            for c in p.iterdir()
        )

    def walk(p: Path) -> None:
        rp = p.resolve()
        if rp in seen:
            return
        if is_run_dir(rp):
            seen.add(rp)
            found.append(rp)
            return
        if rp.is_dir():
            for child in sorted(rp.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    walk(child)

    for raw in paths:
        walk(raw)
    return found


def parse_timestamp(run_dir: Path) -> tuple[datetime, str]:
    # 1. DONE file (e.g. "Wed Dec 16 07:30:54 UTC 2026")
    done = run_dir / "DONE"
    if done.is_file():
        txt = done.read_text(errors="replace").strip()
        m = re.search(
            r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})\s+\S+\s+(\d{4})",
            txt,
        )
        if m:
            dt = datetime(
                int(m.group(6)), MONTHS[m.group(1)], int(m.group(2)),
                int(m.group(3)), int(m.group(4)), int(m.group(5)), tzinfo=timezone.utc,
            )
            return dt, dt.strftime("%Y-%m-%d %H:%MZ")

    # 2. comments.md or dir name ISO timestamp (e.g. 2026-12-16T0434Z)
    sources = [run_dir.name]
    comments = run_dir / "comments.md"
    if comments.is_file():
        sources.insert(0, comments.read_text(errors="replace"))
    for src in sources:
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})T(\d{2})(\d{2})Z", src)
        if m:
            dt = datetime(
                int(m.group(1)), int(m.group(2)), int(m.group(3)),
                int(m.group(4)), int(m.group(5)), tzinfo=timezone.utc,
            )
            return dt, dt.strftime("%Y-%m-%d %H:%MZ")

    # 3. versions.txt line 1 or any YYYY-MM-DD
    ver = run_dir / "versions.txt"
    if ver.is_file():
        sources.insert(0, ver.read_text(errors="replace").splitlines()[0] if ver.stat().st_size else "")
    for src in sources:
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", src)
        if m:
            dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
            return dt, dt.strftime("%Y-%m-%d")

    dt = datetime.fromtimestamp(run_dir.stat().st_mtime, tz=timezone.utc)
    return dt, dt.strftime("%Y-%m-%d %H:%MZ (mtime)")


def parse_machine(run_dir: Path) -> dict[str, Any]:
    mt = run_dir / "machine.txt"
    txt = mt.read_text(errors="replace") if mt.is_file() else ""

    def first(pat: str, default: str = "unknown") -> str:
        m = re.search(pat, txt, flags=re.MULTILINE)
        return m.group(1).strip() if m else default

    arch = first(r"^Architecture:\s*(.+)$")
    if arch == "unknown":
        m = re.search(r"\b(aarch64|arm64|x86_64|amd64)\b", txt)
        arch = m.group(1) if m else "unknown"

    cpu = first(r"^Model name:\s*(.+)$")
    if cpu == "unknown":
        cpu = first(r"machdep\.cpu\.brand_string:\s*(.+)$")
    if cpu == "unknown":
        m = re.search(r"(Apple M\d+(?:\s+\w+)?)", txt)
        cpu = m.group(1) if m else "unknown"

    cores = first(r"^CPU\(s\):\s*(\d+)$")
    if cores == "unknown":
        cores = first(r"hw\.ncpu:\s*(\d+)$")

    ram_gb = "unknown"
    m_mb = re.search(r"node 0 size:\s*(\d+)\s*MB", txt)
    m_gb = re.search(r"(\d+)\s*GB", txt)
    if m_mb:
        ram_gb = f"{round(int(m_mb.group(1)) / 1024)} GB"
    elif m_gb:
        ram_gb = f"{m_gb.group(1)} GB"

    os_label = "unknown"
    m_lin = re.search(r"Linux\s+\S+\s+(\d+\.\d+)", txt)
    m_mac = re.search(r"Darwin\s+\S+\s+(\d+\.\d+)", txt)
    if m_lin:
        os_label = f"Linux {m_lin.group(1)}"
    elif m_mac:
        os_label = f"macOS (Darwin {m_mac.group(1)})"

    l2 = first(r"^L2 cache:\s*(.+)$", "")
    l3 = first(r"^L3 cache:\s*(.+)$", "")
    cache = ", ".join(x for x in [f"L2 {l2}" if l2 else "", f"L3 {l3}" if l3 else ""] if x)

    sig = (arch, cpu, cores, ram_gb)
    return {
        "sig": sig,
        "arch": arch,
        "cpu": cpu,
        "cores": cores,
        "ram_gb": ram_gb,
        "os": os_label,
        "cache": cache or "—",
    }


def parse_manifest_and_comments(run_dir: Path) -> tuple[bool, str, str, str]:
    """`(dirty, commit[:10], ultrafine version, comments)` of a run; "unknown" when not recorded."""
    dirty = False
    commit = "unknown"
    version = "unknown"
    mf = run_dir / "manifest.json"
    if mf.is_file():
        try:
            data = json.loads(mf.read_text(errors="replace"))
            for v in data.values():
                if isinstance(v, dict) and isinstance(v.get("ultrafine"), dict):
                    if v["ultrafine"].get("dirty"):
                        dirty = True
                    if commit == "unknown" and v["ultrafine"].get("commit"):
                        commit = str(v["ultrafine"]["commit"])[:10]
                    if version == "unknown" and v["ultrafine"].get("version"):
                        version = str(v["ultrafine"]["version"])
        except Exception:
            pass

    note = "None"
    cf = run_dir / "comments.md"
    if cf.is_file():
        lines = [
            ln.strip()
            for ln in cf.read_text(errors="replace").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if lines:
            note = " ".join(lines)
    return dirty, commit, version, note


class Anonymizer:
    def __init__(self, mode: str) -> None:
        self.mode = mode  # "all" | "target" | "none"
        self.machine_map: dict[tuple[str, ...], str] = {}
        self.engine_map: dict[str, str] = {"ultrafine": "System-X"}
        self._next_engine = 1

    def machine_id(self, sig: tuple[str, ...]) -> str:
        if sig not in self.machine_map:
            idx = len(self.machine_map)
            label = chr(ord("A") + idx) if idx < 26 else str(idx + 1)
            self.machine_map[sig] = f"Machine-{label}" if self.mode != "none" else f"{sig[1]} ({sig[2]}c, {sig[0]})"
        return self.machine_map[sig]

    def _comp_code(self, family: str) -> str:
        if family not in self.engine_map:
            self.engine_map[family] = f"Engine-{self._next_engine}"
            self._next_engine += 1
        return self.engine_map[family]

    def engine(self, name: str) -> str:
        if self.mode == "none":
            return name
        s = name
        # Target system variants
        s = re.sub(r"\bUltrafineMem0VectorStore\b", "System-X (MemStore)", s)
        s = re.sub(r"\brig-ultrafine\b", "System-X (async)", s, flags=re.IGNORECASE)
        s = re.sub(r"\bultrafine_vec\.search_filtered\b", "System-X filtered", s, flags=re.IGNORECASE)
        s = re.sub(r"\bultrafine_store_mmap\b", "System-X_store_mmap", s, flags=re.IGNORECASE)
        s = re.sub(r"\bultrafine_index_mmap\b", "System-X_index_mmap", s, flags=re.IGNORECASE)
        s = re.sub(r"\bultrafine\b", "System-X", s, flags=re.IGNORECASE)
        s = re.sub(r"\bVerified(Store|Index)\b", r"\1", s)
        if self.mode == "target":
            return s

        # Competitor families (all mode)
        s = re.sub(r"\bMem0\s+", "MemStore ", s)
        s = re.sub(r"\brig-qdrant\b", f"{self._comp_code('Qdrant')} (async)", s, flags=re.IGNORECASE)
        s = re.sub(r"\brig-lancedb\b", f"{self._comp_code('LanceDB')} (async)", s, flags=re.IGNORECASE)
        s = re.sub(r"\bQdrant\s+Edge\b", f"{self._comp_code('Qdrant')} Embedded", s, flags=re.IGNORECASE)
        for fam, name_pat in COMPETITOR_FAMILIES:
            pat = rf"(?<![A-Za-z0-9])(?:{name_pat})(?![A-Za-z0-9])"
            if re.search(pat, s, flags=re.IGNORECASE):
                code = self._comp_code(fam)
                s = re.sub(pat, code, s, flags=re.IGNORECASE)
        s = re.sub(r"\bvec0\b", "indexed", s, flags=re.IGNORECASE)
        # Class names that name their library.
        s = re.sub(r"\bIndexIDMap2\b", "ID map", s)
        s = re.sub(r"\bIndexFlat(IP|L2)\b", r"Flat \1", s)
        s = re.sub(r"\bIDSelector\w*", "ID filter", s)
        return s

    def guarantee(self, g: str) -> str:
        # Archived rows carry the older wording `YES (Lean 0-ax)`.
        g = re.sub(r"YES\s*\(Lean[^)]*\)", "Exact INT16 (Lean spec)", g)
        if self.mode == "none" or not g:
            return g or "—"
        s = g.replace("Exact INT16 (Lean spec)", "Formal exact")
        if self.mode == "all":
            s = s.replace("ADSampling", "Prob")
        return s

    def label(self, text: str) -> str:
        # Strip directory prefixes like bench/cache/cloud/arxiv768_100k
        return Path(text).name if "/" in text else text


def fmt(v: Any, dec: int = 2) -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:.{dec}f}" if dec > 0 else f"{round(v):,}"
    return str(v)


def run_provenance(run_dir: Path) -> tuple[set[str], bool]:
    """Commits and dirtiness recorded inside the run's result files: each JSON's `provenance`
    and every `section_provenance` entry (sections rewritten by `--only-*` passes)."""
    commits: set[str] = set()
    dirty = False
    for jf in run_dir.glob("t*/*.json"):
        try:
            doc = json.loads(jf.read_text(errors="replace"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        provs = [doc.get("provenance")] + list((doc.get("section_provenance") or {}).values())
        for pv in provs:
            if isinstance(pv, dict):
                if pv.get("git_commit"):
                    commits.add(str(pv["git_commit"])[:10])
                dirty = dirty or bool(pv.get("dirty"))
    return commits, dirty


FLAGGED_RUNS: set[str] = set()  # dirty, internally mixed, or off the majority commit (with --allow-mixed)
TRACK_PROBLEMS: list[str] = []
TrackKey = tuple[str, int]


def track_key(row: dict[str, Any], cb: str) -> TrackKey:
    """`(track, requested cores)` of a row in core-budget directory `cb` ("t8"); track "none"
    when the row belongs to no track."""
    if "track" in row:
        return str(row["track"] or "none"), int(row.get("requested_cores") or cb[1:])
    t, n = legacy_track(str(row.get("threads", "")), int(cb[1:]), int(row.get("q", 1) or 1), int(row.get("callers", 1) or 1))
    return t or "none", n


def check_track_row(row: dict[str, Any], key: TrackKey, where: str) -> None:
    """Append to `TRACK_PROBLEMS` what disqualifies `row` from its track table."""
    track, cores = key
    eng = str(row.get("engine"))
    fam = row.get("engine_family") or family_of(eng)
    if track == "none":
        TRACK_PROBLEMS.append(f"{where}: {eng} {row.get('threads')} Q={row.get('q')} at {cores} cores is in no track")
        return
    if track == "nt_q1" and fam in CAPS and not CAPS[fam].supports_intra_query_mt:
        TRACK_PROBLEMS.append(f"{where}: {eng} in nt_q1, but {fam} has no intra-query parallelism")
    obs = row.get("observed_cores_mean", row.get("cores_used"))
    cap = budget_cap(cores)
    if str(row.get("threads")) != "srv" and obs is not None and float(obs) > cap:
        TRACK_PROBLEMS.append(f"{where}: {eng} {track} uses {float(obs):.2f} cores, over its {cores}-core budget (> {cap:.2f})")
    callers = int(row.get("callers", 1) or 1)
    if (cores > 1 and str(row.get("threads")).startswith("1T/") and row.get("filter", "none") == "none"
            and obs is not None and float(obs) < callers_floor(callers)):
        TRACK_PROBLEMS.append(f"{where}: {eng} uses {float(obs):.2f} cores from {callers} one-thread callers "
                              f"(< {callers_floor(callers):.2f}): the callers did not run at once")


def by_track(items: list[tuple[str, dict[str, Any]]], cb: str, where: str) -> list[tuple[TrackKey, list[tuple[str, dict[str, Any]]]]]:
    """`items` grouped by `track_key`, tracks in `TRACKS` order then cores; checks every row."""
    groups: dict[TrackKey, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for rid, row in items:
        key = track_key(row, cb)
        check_track_row(row, key, where)
        groups[key].append((rid, row))
    order: dict[str, int] = {t: i for i, t in enumerate(TRACKS)}
    return sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], len(order)), kv[0][1]))


def track_heading(key: TrackKey) -> list[str]:
    return [f"*Track `{key[0]}`, {key[1]} core{'s' if key[1] != 1 else ''}*", ""]


def active(row: dict[str, Any]) -> str:
    return fmt(row.get("observed_cores_mean", row.get("cores_used")), 2)


# `suites/filtered.py` and `suites/systems.py` (`cliff_dataset`) each time one fixed corpus and filter.
FILTERED_LAYOUT = (
    "Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the "
    "allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: "
    "its allowed rows are clustered.")
CLIFF_LAYOUT = (
    "Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs "
    "of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row "
    "meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.")


def exset_int16(row: dict[str, Any]) -> str:
    """Share of queries equal to the INT16 reference; archived L2 rows hold an f64 comparison there."""
    return "—" if row.get("ref_kind") == "fp64" else fmt(row.get("exact_set_ref"), 3)


MIN_P99_CALLS = 100  # below this the 99th percentile is the slowest call, or interpolated from it


def n_calls(row: dict[str, Any]) -> int | None:
    """Timed calls (blocks of `q` queries) behind a row's percentiles, over all callers; `None` when
    the row does not record its passes."""
    if not row.get("passes") or not row.get("n_timed"):
        return None
    return int(row["passes"]) * math.ceil(int(row["n_timed"]) / int(row.get("q") or 1))


def p99_max(row: dict[str, Any], dec: int = 3) -> list[str]:
    """Cells `calls, p99, max`. p99 is a dash below `MIN_P99_CALLS`; archived rows have no maximum,
    except that with one call every percentile is it."""
    n = n_calls(row)
    top = row.get("max_ms", row.get("p99_ms") if n == 1 else None)
    return [fmt(n, 0), "—" if n is not None and n < MIN_P99_CALLS else fmt(row.get("p99_ms"), dec), fmt(top, dec)]


MIN_SCALING = 1.2


def scaling_warning(one: Iterable[dict[str, Any]], many: Iterable[dict[str, Any]], cores: int, anon: Anonymizer) -> list[str]:
    """Warning above a Pareto section: exact scans whose p50 for one query gains less than
    `MIN_SCALING` from 1 to `cores` threads on the same machine. Scans under 1 ms are left out: they
    are too small to split."""
    base = {(r.get("suite"), r.get("engine")): r["p50_ms"] for r in one if r.get("p50_ms")}
    slow = []
    for r in many:
        t1 = base.get((r.get("suite"), r.get("engine")))
        if t1 is None or t1 < 1.0 or not r.get("p50_ms") or not str(r.get("exactness")).startswith("exact"):
            continue
        if t1 / r["p50_ms"] < MIN_SCALING:
            slow.append((str(r["suite"]), anon.engine(str(r["engine"])), t1, r["p50_ms"], active(r)))
    if not slow:
        return []
    return [f"> **Warning: poor scaling on this machine.** From 1 to {cores} threads these exact scans gain less than "
            f"{MIN_SCALING}x for one query, with their threads busy. Compare engines within this table, not "
            "with other machines or runs.", ">",
            *[f"> - {s}, {e}: {a:.3f} -> {b:.3f} ms ({a / b:.2f}x, {c} active cores)" for s, e, a, b, c in sorted(slow)], ""]


def omitted_note(skips: Iterable[tuple[str, str]], anon: Anonymizer) -> list[str]:
    """Footnote naming the engines a run left out of a Pareto section, from its `skipped_ineligible`
    records `(engine, reason)`."""
    by_reason: dict[str, set[str]] = defaultdict(set)
    for eng, reason in skips:
        by_reason[reason].add(anon.engine(eng))
    return [line for reason, engs in sorted(by_reason.items())
            for line in (f"Only in the 1-core tables: {', '.join(sorted(engs))}. Reason: {reason}.", "")]


def layout_note(rows: Iterable[dict[str, Any]], anon: Anonymizer, indexed: bool) -> list[str]:
    """Footnote for a section with Qdrant HNSW rows: whether their graph was built with payload
    indexes, which add links to it. Read from the rows' `payload_indexes`; for archived rows without
    the field, from `indexed`, what the section's suite did then. Empty without such rows. Goes after
    the section's tables, where the codename is already assigned."""
    layouts: dict[tuple[str, ...], set[str]] = defaultdict(set)
    archived = False
    for r in rows:
        if not re.search(r"\bQdrant\b.*HNSW", str(r.get("engine"))):
            continue
        if "payload_indexes" in r:
            layouts[tuple(r["payload_indexes"])].add(str(r.get("suite") or r.get("dataset") or "arXiv 100k"))
        else:
            archived = True
    q = anon.engine("Qdrant") if layouts or archived else ""
    why = ("Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: "
           "slower, with higher recall. Compare unfiltered rows only between graphs of one kind.")
    if layouts:
        parts = [f"{', '.join(sorted(corpora))}: " + (f"payload-indexed on {', '.join(f'`{f}`' for f in fields)}" if fields
                                                       else "plain, no payload index")
                 for fields, corpora in sorted(layouts.items())]
        return [f"{q} HNSW graphs in this section. {'; '.join(parts)}. {why}", ""]
    if not archived:
        return []
    here, there = (("with payload indexes", "Standalone Pareto builds it without") if indexed
                   else ("without payload indexes", "Batch Throughput and the Filter Selectivity Cliff build it with them"))
    return [f"{q} HNSW graphs in this section are built {here}; {there}. Its default settings add "
            "graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: "
            "slower, with higher recall. Unfiltered rows are not comparable between these sections.", ""]


def callers_note(key: TrackKey, rows: Iterable[dict[str, Any]], anon: Anonymizer, gil_skipped: bool) -> list[str]:
    """Footnotes for an `nt_concurrent` table: engines left out because their binding holds the GIL
    (`gil_skipped`: the run recorded such a skip), or, where a run timed them, how to read their rows."""
    if key[0] != "nt_concurrent":
        return []
    labels = {"qdrant_edge": "Qdrant Edge", "pdx": "PDX"}
    held = [f for f in labels if CAPS[f].holds_gil]
    timed = {r.get("engine_family") or family_of(str(r.get("engine"))) for r in rows} & set(held)
    if not timed:
        return [] if not gil_skipped else [f"Not timed with callers: {' and '.join(anon.engine(labels[f]) for f in held)}. Their Python bindings hold the "
                "GIL during a query, so callers in one process run one at a time.", ""]
    return [line for name in sorted(anon.engine(labels[f]) for f in held if f in timed) for line in (
        f"{name}: the Python binding holds the GIL during a query call, so callers in one process run one at a time. "
        "These rows measure the binding; they do not show how the native engine scales with callers.", "")]


def render_table(headers: list[str], rows: list[tuple[str, list[str]]], dirty_runs: set[str],
                 keys: list[TrackKey] | None = None) -> list[str]:
    """One Markdown table; `keys` (one per row) must all be equal, else a `TRACK_PROBLEMS` entry."""
    if not rows:
        return []
    if keys and len(set(keys)) > 1:
        TRACK_PROBLEMS.append(f"table {headers[:2]} mixes tracks/budgets {sorted(set(keys))}")
    run_ids = sorted({r for r, _ in rows}, key=lambda x: int(x[1:]))
    mixed = len(run_ids) > 1 or bool(FLAGGED_RUNS & set(run_ids))
    out: list[str] = []
    if mixed:
        tagged = [f"{r}(!)" if r in dirty_runs else r for r in run_ids]
        out.append(f"> **Mixed runs:** rows stitched across {', '.join(tagged)}.")
        out.append("")
        hdr = headers + ["Run"]
    else:
        hdr = headers
    out.append("| " + " | ".join(hdr) + " |")
    out.append("| " + " | ".join(["---"] * len(hdr)) + " |")
    for rid, cols in rows:
        tag = f"{rid}(!)" if rid in dirty_runs else rid
        out.append("| " + " | ".join(cols + ([tag] if mixed else [])) + " |")
    out.append("")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Consolidate latest benchmark runs into Markdown.")
    ap.add_argument("paths", nargs="+", type=Path, help="Run directories or parent directory")
    ap.add_argument("-o", "--out", type=Path, default=Path("bench_summary.md"), help="Output Markdown path")
    ap.add_argument("--key", type=Path, default=Path("bench_key.md"), help="Deanonymization key path, written with --anonymize all or target")
    ap.add_argument("--anonymize", "--anon", dest="anon", choices=["all", "target", "none"], default="none",
                    help="Replace machine names and every engine name (all) or only ultrafine's (target); writes --key")
    ap.add_argument("--skip-dirty", action="store_true", help="Exclude runs with dirty=true in manifest.json")
    ap.add_argument("--commit", help="Commit prefix: start from the latest run of this commit instead of the latest run")
    ap.add_argument("--all", action="store_true", help="Take every found run instead of one commit and version")
    ap.add_argument(
        "--allow-mixed", action="store_true",
        help="Render runs from several commits, dirty trees or partially updated files, under a MIXED/DIRTY RUNS banner",
    )
    args = ap.parse_args()

    run_dirs = discover_runs(args.paths)
    if not run_dirs:
        raise SystemExit("No benchmark run directories found.")

    runs: list[dict[str, Any]] = []
    for rd in run_dirs:
        dt, dt_str = parse_timestamp(rd)
        mach = parse_machine(rd)
        dirty, commit, version, note = parse_manifest_and_comments(rd)
        file_commits, file_dirty = run_provenance(rd)
        dirty = dirty or file_dirty
        if args.skip_dirty and dirty:
            continue
        commits = file_commits | ({commit} if commit != "unknown" else set())
        # git_commit is the full hash, the manifest's commit its first 10 characters.
        commits = {c[:10] for c in commits} or {"unknown"}
        runs.append({
            "dir": rd, "dt": dt, "dt_str": dt_str, "mach": mach,
            "dirty": dirty, "commit": commit, "version": version, "note": note, "commits": commits,
        })

    runs.sort(key=lambda r: (r["dt"], r["dir"].name))
    if not runs:
        raise SystemExit("No benchmark runs left after --skip-dirty.")
    if args.all and args.commit:
        raise SystemExit("--all and --commit exclude each other.")
    sel_note = "every found run (`--all`)"
    if not args.all:
        pool = [r for r in runs if any(c.startswith(args.commit) for c in r["commits"])] if args.commit else runs
        if not pool:
            avail = sorted({c for r in runs for c in r["commits"]})
            raise SystemExit(f"no run with commit {args.commit!r}; found: {', '.join(avail)}")
        anchor = pool[-1]
        sel = (anchor["commits"], anchor["version"])
        runs = [r for r in runs if (r["commits"], r["version"]) == sel]
        sel_note = (f"latest run{' of commit `' + args.commit + '`' if args.commit else ''} "
                    f"(`{anchor['dir'].name}`) and runs with its commit `{'/'.join(sorted(sel[0]))}` and version `{sel[1]}`")
        print(f"Selected {len(runs)} run(s) at commit {'/'.join(sorted(sel[0]))}, version {sel[1]} "
              f"(latest: {anchor['dir'].name}):")
        for r in runs:
            print(f"  {r['dir'].name}")
    all_commits = sorted({c for r in runs for c in r["commits"]})
    problems = []
    if len(all_commits) > 1:
        problems.append(f"runs from {len(all_commits)} commits: {', '.join(all_commits)}")
    for r in runs:
        why = []
        if r["dirty"]:
            why.append("dirty tree")
        if len(r["commits"]) > 1:
            why.append(f"files from commits {', '.join(sorted(r['commits']))}")
        if "unknown" in r["commits"]:
            why.append("no commit recorded")
        if why:
            problems.append(f"{r['dir'].name}: {'; '.join(why)}")
    if problems and not args.allow_mixed:
        raise SystemExit(
            "refusing to merge mixed or dirty runs (pass --allow-mixed to render them with a banner):\n  "
            + "\n  ".join(problems)
        )
    majority = max(all_commits, key=lambda c: sum(c in r["commits"] for r in runs)) if all_commits else None
    anon = Anonymizer(args.anon)
    dirty_runs: set[str] = set()
    machines_meta: dict[str, dict[str, Any]] = {}
    machine_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Storage: data[mid][core_budget][section][key] = (run_id, payload)
    data: dict[str, dict[str, dict[str, dict[Any, tuple[str, Any]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )

    q1_skips: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)  # Pareto engines not run, with reasons
    gil_skips: set[tuple[str, str]] = set()  # (machine, core budget) whose callers cells left out GIL-holding bindings
    k: tuple[Any, ...]
    for idx, r in enumerate(runs, 1):
        rid = f"R{idx}"
        r["rid"] = rid
        if r["dirty"]:
            dirty_runs.add(rid)
        if problems and (r["dirty"] or r["commits"] != {majority}):
            FLAGGED_RUNS.add(rid)
        mid = anon.machine_id(r["mach"]["sig"])
        machines_meta[mid] = r["mach"]
        machine_runs[mid].append(r)

        for tdir in sorted(r["dir"].iterdir()):
            if not (tdir.is_dir() and re.fullmatch(r"t\d+", tdir.name)):
                continue
            cb = tdir.name
            for jf in sorted(tdir.glob("*.json")):
                try:
                    doc = json.loads(jf.read_text(errors="replace"))
                except Exception:
                    continue
                name = jf.name
                for s in [*doc.get("skipped_ineligible", []), *doc.get("filter_cliff_skipped_ineligible", [])] if isinstance(doc, dict) else []:
                    if s.get("track") == "nt_concurrent" and "GIL" in str(s.get("reason")):
                        gil_skips.add((mid, cb))
                    if name == "v2_standalone_pareto.json":
                        q1_skips[(mid, cb)].add((str(s.get("engine")), str(s.get("reason"))))

                if name == "v2_standalone_pareto.json":
                    for row in doc.get("rows", []):
                        k = (row.get("suite"), str(row.get("threads", "")), row.get("engine"))
                        data[mid][cb]["pareto"][k] = (rid, row)

                elif name == "v3_pdx_head_to_head.json":
                    for row in doc.get("rows", []):
                        k = (row.get("suite"), str(row.get("threads", "")), row.get("engine"))
                        data[mid][cb]["pdx"][k] = (rid, row)

                elif name == "batch_competitors.json":
                    for row in doc.get("rows", []):
                        k = (row.get("dataset"), str(row.get("filter")), int(row.get("q", 0)), row.get("engine"),
                             int(row.get("callers", 1)))
                        data[mid][cb]["batch"][k] = (rid, row)

                elif name == "filtered_results.json":
                    for row in doc.get("rows", []):
                        k = (float(row.get("selectivity_pct", 0)), str(row.get("threads", "")), row.get("engine"))
                        data[mid][cb]["filtered"][k] = (rid, row)

                elif name == "v4_sparse_hybrid.json":
                    for row in doc.get("rows", []):
                        k = (row.get("dataset"), row.get("mode"), str(row.get("threads", "")), row.get("engine"))
                        data[mid][cb]["sparse_hybrid"][k] = (rid, row)

                elif name == "rig_competitors.json":
                    for eng, bs in doc.get("build_s", {}).items():
                        bt = doc.get("build_threads", {}).get(eng)
                        data[mid][cb]["rig_build"][(eng,)] = (rid, {"engine": eng, "build_s": bs, "build_threads": bt})
                    for row in doc.get("rows", []):
                        k = (str(row.get("filter")), int(row.get("concurrency", 0)), row.get("engine"))
                        data[mid][cb]["rig_comp"][k] = (rid, row)

                elif name.startswith("rig_sweep_"):
                    lbl = anon.label(str(doc.get("label", jf.stem)))
                    for row in doc.get("sweep", []):
                        k = (lbl, int(row.get("q", 0)))
                        data[mid][cb]["rig_sweep"][k] = (rid, {**row, "_label": lbl})

                elif name == "v2_standalone_systems.json":
                    for row in doc.get("filter_selectivity_cliff", []):
                        k = (float(row.get("selectivity_pct", 0)), str(row.get("threads", "")), row.get("engine"))
                        data[mid][cb]["cliff"][k] = (rid, row)
                    for row in doc.get("cold_start_mmap", []):
                        k = (row.get("corpus"), row.get("engine"))
                        data[mid][cb]["cold"][k] = (rid, row)
                    for row in doc.get("certificate_histogram", []):
                        k = (row.get("dataset"),)
                        data[mid][cb]["cert"][k] = (rid, row)
                    churn = doc.get("churn_compact", {})
                    for mode, mdoc in churn.get("ultrafine", {}).items():
                        data[mid][cb]["churn_uf"][(mode,)] = (rid, mdoc)
                    for row in churn.get("competitor_deletes", []):
                        data[mid][cb]["churn_del"][(row.get("engine"),)] = (rid, row)
                    for row in doc.get("reader_stalls", []):
                        data[mid][cb]["stalls"][(row.get("policy"),)] = (rid, row)
                    dim_mmr = doc.get("dimensions_and_mmr", {})
                    for row in dim_mmr.get("dimensions", []):
                        data[mid][cb]["dims"][(int(row.get("dim", 0)),)] = (rid, row)
                    for mkey, mval in dim_mmr.get("mmr", {}).items():
                        data[mid][cb]["mmr"][(mkey,)] = (rid, mval)

                elif name == "v2_integration_mem0.json":
                    for row in doc.get("concurrent_churn", []):
                        data[mid][cb]["mem0_churn"][(row.get("engine"),)] = (rid, row)
                    for row in doc.get("temporal_filters", []):
                        data[mid][cb]["mem0_temp"][(int(row.get("n_docs", 0)), row.get("engine"))] = (rid, row)
                    sb = doc.get("search_batch", [])
                    # Archived runs hold one dict, measured on UltrafineMem0VectorStore only.
                    if isinstance(sb, dict):
                        sb = [{"engine": "UltrafineMem0VectorStore", **sb}]
                    for row in sb:
                        data[mid][cb]["mem0_batch"][(row.get("engine"),)] = (rid, row)

    # A run's directory name holds the machine type and the commit.
    blind = args.anon != "none"
    if blind:
        sel_note = "withheld (anonymized)"
        for r in runs:
            problems = [p.replace(r["dir"].name, r["rid"]) for p in problems]

    # Render consolidated Markdown
    md: list[str] = [
        "# Consolidated Benchmark Summary",
        "",
        f"- **Deduplication rule:** latest run timestamp per `(machine, core_budget, benchmark, workload, engine)`",
        f"- **Anonymization mode:** `{args.anon}`",
        f"- **Run selection:** {sel_note}",
        f"- **Runs ingested:** {len(runs)}",
        "",
    ]
    if problems:
        md += [
            "> **MIXED/DIRTY RUNS** (rendered with `--allow-mixed`): rows from different commits, dirty",
            "> trees or partially updated files are not comparable. Tagged rows: `(!)` dirty, Run column",
            "> names the source run.",
            ">",
            *[f"> - {p}" for p in problems],
            "",
        ]
    md += [
        "## Hardware & Run Inventory",
        "",
        "| Machine | Arch | CPU | Cores | RAM | OS | Cache | Runs | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mid, m in machines_meta.items():
        rlist = machine_runs[mid]
        rtags = ", ".join(f"{r['rid']}{'' if blind else '@' + '/'.join(sorted(r['commits']))}{'(dirty)' if r['dirty'] else ''}"
                          for r in rlist)
        # Free text: names engines, files and machine types.
        notes = ("Withheld (anonymized)." if blind else
                 "; ".join(sorted({r["note"] for r in rlist if r["note"] != "None"})) or "No irregularities noted.")
        cpu_disp = m["cpu"] if args.anon == "none" else f"{m['arch']} ({m['cores']} cores)"
        md.append(
            f"| {mid} | {m['arch']} | {cpu_disp} | {m['cores']} | {m['ram_gb']} | {m['os']} | {m['cache']} | {rtags} | {notes} |"
        )
    md.append("")

    for mid in machines_meta:
        m = machines_meta[mid]
        md.append(f"## {mid} ({m['arch']}, {m['cores']} cores, {m['ram_gb']}, {m['os']})")
        md.append("")

        core_budgets = sorted(data[mid].keys(), key=lambda c: int(c[1:]))
        for cb in core_budgets:
            secs = data[mid][cb]
            md.append(f"### Core Budget: `{cb}`")
            md.append("")
            if m["cores"].isdigit() and 1 < int(cb[1:]) < int(m["cores"]):
                md += [f"A scaling check between 1 and all {m['cores']} cores: `run_stage4.sh` times only "
                       f"{anon.engine('ultrafine')} and {anon.engine('FAISS')} Flat here. The other engines are in the "
                       "1-core and all-core tables.", ""]

            # 1. Standalone Pareto
            if secs.get("pareto"):
                md.append("#### Standalone Recall / Latency Pareto")
                md.append("")
                if cb != "t1":
                    md.extend(scaling_warning((r for _, r in data[mid].get("t1", {}).get("pareto", {}).values()),
                                              (r for _, r in secs["pareto"].values()), int(cb[1:]), anon))
                by_suite: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
                for (_, _, _), pair in secs["pareto"].items():
                    by_suite[str(pair[1].get("suite"))].append(pair)
                for suite, items in sorted(by_suite.items()):
                    md.append(f"**{suite}**")
                    md.append("")
                    for tk, titems in by_track(items, cb, f"{mid}/{cb} {suite}"):
                        md.extend(track_heading(tk))
                        rows = []
                        for rid, row in sorted(titems, key=lambda x: (str(x[1].get("threads")), anon.engine(str(x[1].get("engine"))))):
                            rows.append((rid, [
                                anon.engine(str(row.get("engine"))),
                                str(row.get("threads", "—")),
                                fmt(row.get("ram_mb"), 1),
                                fmt(row.get("build_s"), 2),
                                fmt(row.get("p50_ms"), 3),
                                fmt(row.get("p99_ms"), 3),
                                fmt(row.get("qps"), 0),
                                active(row),
                                fmt(row.get("recall_fp32"), 4),
                                fmt(row.get("exact_set_fp32"), 3),
                                exset_int16(row),
                                anon.guarantee(str(row.get("guarantee", "—"))),
                            ]))
                        md.extend(render_table(
                            ["Engine", "Threads", "RAM MB", "Build s", "p50 ms", "p99 ms", "QPS", "Active Cores", "Recall",
                             "ExSet", "ExSet INT16", "Guarantee"],
                            rows, dirty_runs, [track_key(r, cb) for _, r in titems],
                        ))

                md.extend(omitted_note(q1_skips.get((mid, cb), ()), anon))
                md.extend(layout_note((r for _, r in secs["pareto"].values()), anon, indexed=False))

            # 2. Early-termination Head-to-Head
            if secs.get("pdx"):
                md.append("#### Early-Termination Head-to-Head")
                md.append("")
                by_suite = defaultdict(list)
                for _, pair in secs["pdx"].items():
                    by_suite[str(pair[1].get("suite"))].append(pair)
                for suite, items in sorted(by_suite.items()):
                    md.append(f"**{suite}**")
                    md.append("")
                    for tk, titems in by_track(items, cb, f"{mid}/{cb} {suite}"):
                        md.extend(track_heading(tk))
                        rows = []
                        for rid, row in sorted(titems, key=lambda x: (str(x[1].get("threads")), anon.engine(str(x[1].get("engine"))))):
                            rows.append((rid, [
                                anon.engine(str(row.get("engine"))),
                                str(row.get("threads", "—")),
                                fmt(row.get("ram_mb"), 1),
                                fmt(row.get("build_s"), 2),
                                fmt(row.get("p50_ms"), 3),
                                fmt(row.get("p99_ms"), 3),
                                fmt(row.get("qps"), 0),
                                active(row),
                                fmt(row.get("recall_fp32"), 4),
                                fmt(row.get("exact_set_fp32"), 3),
                                exset_int16(row),
                                anon.guarantee(str(row.get("guarantee", "—"))),
                            ]))
                        md.extend(render_table(
                            ["Engine", "Threads", "RAM MB", "Build s", "p50 ms", "p99 ms", "QPS", "Active Cores", "Recall",
                             "ExSet", "ExSet INT16", "Guarantee"],
                            rows, dirty_runs, [track_key(r, cb) for _, r in titems],
                        ))

            # 3. Batch Competitors
            if secs.get("batch"):
                md.append("#### Batch Throughput")
                md.append("")
                md += [f"Batch p99 is a dash below {MIN_P99_CALLS} timed batches. Batch max is a dash where the run did not "
                       "record it.", ""]
                by_df: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
                for (ds, flt, _, _, _), pair in secs["batch"].items():
                    by_df[(str(ds), str(flt))].append(pair)
                for (ds, flt), items in sorted(by_df.items()):
                    md.append(f"**{ds} — filter: `{flt}`**")
                    md.append("")
                    for tk, titems in by_track(items, cb, f"{mid}/{cb} batch {ds} {flt}"):
                        md.extend(track_heading(tk))
                        rows = []
                        for rid, row in sorted(titems, key=lambda x: (anon.engine(str(x[1].get("engine"))), int(x[1].get("q", 0)))):
                            rows.append((rid, [
                                anon.engine(str(row.get("engine"))),
                                str(row.get("q")) + ("" if int(row.get("callers", 1)) == 1 else f" x{row.get('callers')} callers"),
                                str(row.get("batch_mode", "—")),
                                fmt(row.get("p50_ms"), 3),
                                *p99_max(row),
                                fmt(row.get("ms_per_query"), 3),
                                fmt(row.get("qps"), 0),
                                active(row),
                                fmt(row.get("exset"), 3),
                                exset_int16(row),
                            ]))
                        md.extend(render_table(
                            ["Engine", "Q", "Batch Mode", "Batch p50 ms", "Timed batches", "Batch p99 ms", "Batch max ms", "ms/q", "QPS", "Active Cores", "ExSet",
                             "ExSet INT16"],
                            rows, dirty_runs, [track_key(r, cb) for _, r in titems],
                        ))
                        md.extend(callers_note(tk, (r for _, r in titems), anon, (mid, cb) in gil_skips))

                md.extend(layout_note((r for _, r in secs["batch"].values()), anon, indexed=True))

            # 4. Filtered Results
            if secs.get("filtered"):
                md += ["#### Filtered Search (Selectivity Sweep)", "", FILTERED_LAYOUT, ""]
                fitems = [pair for _, pair in sorted(
                    secs["filtered"].items(), key=lambda x: (x[0][0], anon.engine(str(x[0][2])), x[0][1]))]
                for tk, titems in by_track(fitems, cb, f"{mid}/{cb} filtered"):
                    md.extend(track_heading(tk))
                    rows = []
                    for rid, row in titems:
                        rows.append((rid, [
                            f"{fmt(row.get('selectivity_pct'), 0)}%",
                            anon.engine(str(row.get("engine"))),
                            str(row.get("threads", "—")),
                            fmt(row.get("ms_per_q"), 3),
                            fmt(row.get("qps"), 0),
                            active(row),
                            fmt(row.get("recall_fp32"), 3),
                            fmt(row.get("exact_set_fp32"), 3),
                            exset_int16(row),
                            fmt(row.get("mean_exact_reads"), 1),
                        ]))
                    md.extend(render_table(
                        ["Selectivity", "Engine", "Threads", "ms/q", "QPS", "Active Cores", "Recall", "ExSet", "ExSet INT16",
                         "Exact Reads"],
                        rows, dirty_runs, [track_key(r, cb) for _, r in titems],
                    ))
                    md.extend(callers_note(tk, (r for _, r in titems), anon, (mid, cb) in gil_skips))

            # 5. Selectivity Cliff & Systems Profile
            if secs.get("cliff"):
                md += ["#### Filter Selectivity Cliff (Systems)", "", CLIFF_LAYOUT, ""]
                citems = [pair for _, pair in sorted(
                    secs["cliff"].items(), key=lambda x: (x[0][0], anon.engine(str(x[0][2])), x[0][1]))]
                for tk, titems in by_track(citems, cb, f"{mid}/{cb} filter cliff"):
                    md.extend(track_heading(tk))
                    rows = []
                    for rid, row in titems:
                        rows.append((rid, [
                            f"{float(row.get('selectivity_pct', 0)):g}%",
                            anon.engine(str(row.get("engine"))),
                            str(row.get("threads", "—")),
                            fmt(row.get("p50_ms"), 3),
                            fmt(row.get("p99_ms"), 3),
                            fmt(row.get("qps"), 0),
                            active(row),
                            fmt(row.get("recall_fp32"), 3),
                            fmt(row.get("exact_set_fp32"), 3),
                            exset_int16(row),
                        ]))
                    md.extend(render_table(
                        ["Selectivity", "Engine", "Threads", "p50 ms", "p99 ms", "QPS", "Active Cores", "Recall", "ExSet",
                         "ExSet INT16"],
                        rows, dirty_runs, [track_key(r, cb) for _, r in titems],
                    ))
                    md.extend(callers_note(tk, (r for _, r in titems), anon, (mid, cb) in gil_skips))

                md.extend(layout_note((r for _, r in secs["cliff"].values()), anon, indexed=True))

            if secs.get("cold"):
                md.append("#### Fresh-Process Open & RSS (median of runs)")
                md.append("")
                md.append("Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is "
                          "page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after "
                          "100 distinct queries. Cached: share of the engine's files in the page cache before the runs "
                          "(— = not measured).")
                md.append("")
                rows = []
                for (corpus, _), (rid, row) in sorted(
                    secs["cold"].items(), key=lambda x: (str(x[0][0]), anon.engine(str(x[0][1])))
                ):
                    rows.append((rid, [
                        str(corpus),
                        anon.engine(str(row.get("engine"))),
                        fmt(row.get("load_ms"), 2),
                        (f"{fmt(row.get('load_ms_min'), 1)}–{fmt(row.get('load_ms_max'), 1)} (n={row['runs']})"
                         if "runs" in row else "—"),
                        fmt(row.get("first_q_ms"), 2),
                        fmt(row.get("rss_anon_delta_mb"), 1),
                        fmt(row.get("rss_file_delta_1q_mb"), 1),
                        fmt(row.get("rss_file_delta_100q_mb", row.get("rss_file_delta_mb")), 1),
                        fmt(row.get("rss_delta_load_mb"), 1),
                        fmt(row.get("rss_delta_queries_mb"), 1),
                        fmt(row.get("cached_pct"), 1),
                        str(row.get("page_cache", "—")) + ("" if "cached_pct" in row else " (unverified)"),
                    ]))
                md.extend(render_table(
                    ["Corpus", "Engine", "Load ms", "Load range", "First Q ms", "Δ Anon MB", "Δ File MB (1q)",
                     "Δ File MB (100q)", "Δ RSS open MB", "Δ RSS queries MB", "Cached %", "Cache"],
                    rows, dirty_runs,
                ))
                if any(str(r.get("engine")) == "zvec_ram" for _, r in secs["cold"].values()):
                    z = anon.engine("zvec_ram")
                    md += [f"{z} opens lazily: its first query copies the vectors into private memory (Δ Anon). Its time to "
                           "readiness is Load ms + First Q ms, not Load ms.", ""]

            if secs.get("churn_uf") or secs.get("churn_del"):
                md.append("#### Churn, Compaction & Deletes")
                md.append("")
                rows = []
                for (mode,), (rid, mdoc) in sorted(secs.get("churn_uf", {}).items()):
                    ops = mdoc.get("op_latencies", {})
                    rows.append((rid, [
                        f"System-X ({mode})" if args.anon != "none" else f"ultrafine ({mode})",
                        fmt(mdoc.get("compact_ms"), 1),
                        fmt((mdoc.get("compact_reader") or {}).get("p99_ms"), 3),
                        fmt(ops.get("search", {}).get("p50_ms"), 3),
                        fmt(ops.get("upsert", {}).get("p50_ms"), 3),
                        fmt(ops.get("update", {}).get("p50_ms"), 3),
                        fmt(ops.get("delete", {}).get("p50_ms"), 3),
                    ]))
                md.extend(render_table(
                    ["Mode", "Compact ms", "Search p99 during compact ms", "Search p50 ms", "Upsert p50 ms", "Update p50 ms", "Delete p50 ms"],
                    rows, dirty_runs,
                ))
                drows = []
                for _, (rid, row) in sorted(secs.get("churn_del", {}).items(), key=lambda x: anon.engine(str(x[0][0]))):
                    drows.append((rid, [
                        anon.engine(str(row.get("engine"))),
                        fmt(row.get("p50_ms"), 2),
                        fmt(row.get("p99_ms") if "p95_ms" in row else None, 2),  # one rebuild: no percentiles
                        fmt(row.get("qps"), 1),
                    ]))
                md.extend(render_table(["Competitor Delete", "p50 ms", "p99 ms", "QPS"], drows, dirty_runs))

            if secs.get("stalls"):
                md.append("#### Reader Latency Under Writes & Compaction")
                md.append("")
                rows = []
                for (policy,), (rid, row) in sorted(secs["stalls"].items()):
                    ph = row.get("phases", {})
                    cells = [str(policy), fmt(row.get("write_svc", {}).get("p99_ms"), 3), fmt(row.get("compact_ms"), 1)]
                    for phase in ("steady", "writes", "compact"):
                        lat = ph.get(phase, {}).get("lat", {})
                        cells += [fmt(lat.get("p99_ms"), 3), fmt(lat.get("max_ms"), 3)]
                    rows.append((rid, cells))
                md.extend(render_table(
                    ["fsync", "Write svc p99 ms", "Compact ms", "Steady p99", "Steady max",
                     "Writes p99", "Writes max", "Compact p99", "Compact max"],
                    rows, dirty_runs,
                ))

            if secs.get("cert"):
                md.append("#### Certificate Pruning Histogram")
                md.append("")
                rows = []
                for (ds,), (rid, row) in sorted(secs["cert"].items()):
                    rows.append((rid, [
                        str(ds),
                        fmt(row.get("sure_winners_mean"), 2),
                        fmt(row.get("boundary_mean"), 2),
                        fmt(row.get("exact_reads_mean"), 2),
                        fmt(row.get("exact_reads_p95"), 1),
                        fmt(row.get("exact_reads_max"), 0),
                        f"{fmt(row.get('pruning_rate_pct'), 2)}%",
                    ]))
                md.extend(render_table(
                    ["Dataset", "Sure Winners", "Boundary", "Reads Mean", "Reads p95", "Reads Max", "Pruning"],
                    rows, dirty_runs,
                ))

            if secs.get("dims") or secs.get("mmr"):
                md.append("#### Dimension Scaling & MMR")
                md.append("")
                rows = []
                for (dim,), (rid, row) in sorted(secs.get("dims", {}).items()):
                    rows.append((rid, [
                        str(dim), str(row.get("padded_dim")),
                        fmt(row.get("ram_mb"), 1), fmt(row.get("fp32_ram_mb"), 1),
                        fmt(row.get("p50_ms"), 3), fmt(row.get("p99_ms"), 3), fmt(row.get("qps"), 0),
                    ]))
                md.extend(render_table(
                    ["Dim", "Padded", "RAM MB", "FP32 MB", "p50 ms", "p99 ms", "QPS"], rows, dirty_runs,
                ))
                mrows = []
                for (mkey,), (rid, row) in sorted(secs.get("mmr", {}).items()):
                    mrows.append((rid, [str(mkey), fmt(row.get("p50_ms"), 3), fmt(row.get("p99_ms"), 3), fmt(row.get("qps"), 0)]))
                md.extend(render_table(["MMR Variant", "p50 ms", "p99 ms", "QPS"], mrows, dirty_runs))

            # 6. Sparse & Hybrid
            if secs.get("sparse_hybrid"):
                md.append("#### Sparse & Hybrid (RRF)")
                md.append("")
                rows = []
                for (ds, mode, th, _), (rid, row) in sorted(
                    secs["sparse_hybrid"].items(),
                    key=lambda x: (str(x[0][0]), str(x[0][1]), anon.engine(str(x[0][3])), str(x[0][2])),
                ):
                    rows.append((rid, [
                        str(ds), str(mode), anon.engine(str(row.get("engine"))),
                        str(row.get("threads", "—")), fmt(row.get("build_s"), 2),
                        fmt(row.get("p50_ms"), 3), fmt(row.get("p99_ms"), 3),
                        fmt(row.get("exact_set"), 3), fmt(row.get("ndcg10"), 4),
                    ]))
                md.extend(render_table(
                    ["Dataset", "Mode", "Engine", "Threads", "Build s", "p50 ms", "p99 ms", "ExSet", "nDCG@10"],
                    rows, dirty_runs,
                ))

            # 7. Concurrent Async Framework (Rig) & Sweep
            if secs.get("rig_comp"):
                md.append("#### Concurrent Async Benchmark")
                md.append("")
                rows = []
                for (flt, conc, _), (rid, row) in sorted(
                    secs["rig_comp"].items(),
                    key=lambda x: (str(x[0][0]), x[0][1], anon.engine(str(x[0][2]))),
                ):
                    rows.append((rid, [
                        str(flt), str(conc), anon.engine(str(row.get("engine"))),
                        fmt(row.get("p50_ms"), 2), fmt(row.get("p99_ms"), 2),
                        fmt(row.get("qps"), 0), fmt(row.get("exset"), 3),
                        fmt(row.get("heartbeat_p99_ms"), 2), fmt(row.get("heartbeat_max_ms"), 2),
                    ]))
                md.extend(render_table(
                    ["Filter", "Conc", "Engine", "p50 ms", "p99 ms", "QPS", "ExSet", "Heartbeat p99 ms",
                     "Heartbeat Max ms"],
                    rows, dirty_runs,
                ))

            if secs.get("rig_sweep"):
                md.append("#### Target Concurrency Sweep")
                md.append("")
                rows = []
                for (lbl, q), (rid, row) in sorted(secs["rig_sweep"].items()):
                    rows.append((rid, [
                        str(lbl), str(q), fmt(row.get("p50_ms"), 2), fmt(row.get("p99_ms"), 2),
                        fmt(row.get("ms_per_query"), 2), fmt(row.get("qps"), 1),
                        fmt(row.get("pass1_gb_s"), 1), fmt(row.get("exset"), 3),
                    ]))
                md.extend(render_table(
                    ["Dataset", "Q", "p50 ms", "p99 ms", "ms/q", "QPS", "Pass1 GB/s", "ExSet"],
                    rows, dirty_runs,
                ))

            # 8. Mem0 Integration
            if secs.get("mem0_churn"):
                md.append("#### Memory Store Integration — Concurrent Churn")
                md.append("")
                rows = []
                for _, (rid, row) in sorted(secs["mem0_churn"].items(), key=lambda x: anon.engine(str(x[0][0]))):
                    ops = row.get("op_latencies", {})
                    rows.append((rid, [
                        anon.engine(str(row.get("engine"))),
                        fmt(row.get("ops_per_sec"), 0),
                        "—" if not row.get("ops_per_sec_runs") else
                        f"{fmt(min(row['ops_per_sec_runs']), 0)}–{fmt(max(row['ops_per_sec_runs']), 0)} ({row['reps']})",
                        f"{row.get('n_ops', '—')} / {fmt(row.get('wall_s'), 1)}",
                        str(row.get("durability", "—")),
                        fmt(ops.get("search", {}).get("p50_ms"), 2),
                        fmt(ops.get("insert", {}).get("p50_ms"), 2),
                        fmt(ops.get("update", {}).get("p50_ms"), 2),
                        fmt(ops.get("delete", {}).get("p50_ms"), 2),
                        fmt(ops.get("search", {}).get("p99_ms"), 1),
                        fmt(max((ops[k]["p99_ms"] for k in ("insert", "update", "delete") if "p99_ms" in ops.get(k, {})), default=None), 1),
                        fmt(max((v["max_ms"] for v in ops.values() if "max_ms" in v), default=None), 0),
                        str(row.get("n_slow_ops", "—")),
                        "—" if row.get("generations") is None else str(row["generations"]),
                        f"{row.get('errors', 0)}/{row.get('resurrections', 0)}",
                    ]))
                md.extend(render_table(
                    ["Engine", "Ops/s", "Ops/s range (runs)", "Ops / s window", "Durability", "Search p50", "Insert p50", "Update p50", "Delete p50",
                     "Search p99", "Write p99 (worst op)", "Max ms", "Ops >50 ms", "Ckpt + compact", "Err/Resurr"],
                    rows, dirty_runs,
                ))
                for _, row in secs["mem0_churn"].values():
                    if "qdrant" in str(row.get("engine")).lower() and float(row.get("window_s") or 5.0) < 5.0:
                        md += [f"{anon.engine(str(row['engine']))} flushes its WAL every 5 s and the window is "
                               f"{fmt(row['window_s'], 1)} s, so its times may include no flush.", ""]

            if secs.get("mem0_temp"):
                md.append("#### Memory Store Integration — Temporal Filters")
                md.append("")
                rows = []
                for (nd, _), (rid, row) in sorted(
                    secs["mem0_temp"].items(), key=lambda x: (x[0][0], anon.engine(str(x[0][1])))
                ):
                    rows.append((rid, [
                        f"{nd:,}", anon.engine(str(row.get("engine"))),
                        fmt(row.get("p50_ms"), 3), fmt(row.get("p99_ms"), 3),
                        fmt(row.get("qps"), 0), fmt(row.get("exact_set_fp32"), 3),
                    ]))
                md.extend(render_table(["Docs", "Engine", "p50 ms", "p99 ms", "QPS", "ExSet"], rows, dirty_runs))

            if secs.get("mem0_batch"):
                md.append("#### Memory Store Integration — Batch Search")
                md.append("")
                rows = []
                for _, (rid, row) in sorted(secs["mem0_batch"].items(), key=lambda x: anon.engine(str(x[0][0]))):
                    rows.append((rid, [
                        anon.engine(str(row.get("engine"))),
                        fmt(row.get("sequential_ms"), 2),
                        fmt(row.get("search_batch_ms"), 2),
                        fmt(row.get("ms_per_query"), 3),
                        f"{fmt(row.get('speedup'), 2)}x",
                        fmt(row.get("exact_set_fp32"), 3),
                    ]))
                md.extend(render_table(
                    ["Engine", "Seq ms", "Batch ms", "ms/q", "Speedup", "ExSet"], rows, dirty_runs,
                ))

    if TRACK_PROBLEMS and not args.allow_mixed:
        raise SystemExit("refusing to render track violations (pass --allow-mixed to render them with a banner):\n  "
                         + "\n  ".join(TRACK_PROBLEMS))
    if TRACK_PROBLEMS:
        at = md.index("## Hardware & Run Inventory")
        md[at:at] = ["> **TRACK VIOLATIONS** (rendered with `--allow-mixed`): these rows break a track rule",
                     "> (`harness/capabilities.py`) and are not comparable within their table.", ">",
                     *[f"> - {anon.engine(p)}" for p in TRACK_PROBLEMS], ""]
    args.out.write_text("\n".join(md).rstrip() + "\n")
    print(f"Wrote consolidated report: {args.out} ({len(runs)} runs, {len(machines_meta)} machine(s))")

    if args.anon != "none":
        key_md = [
            "# Deanonymization Key (DO NOT UPLOAD IF KEEPING BLIND)",
            "",
            "## Machines & Runs",
            "",
            "| Machine ID | Real CPU | Arch | Cores | RAM | OS | Run IDs (UTC / Commit / Dir) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for mid, m in machines_meta.items():
            rinfo = "<br>".join(
                f"`{r['rid']}` {r['dt_str']} `{r['commit']}` `{r['dir'].name}`" for r in machine_runs[mid]
            )
            key_md.append(
                f"| {mid} | {m['cpu']} | {m['arch']} | {m['cores']} | {m['ram_gb']} | {m['os']} | {rinfo} |"
            )
        key_md += [
            "",
            "## Engine Codenames",
            "",
            "| Codename | Real Engine Family |",
            "| --- | --- |",
        ]
        for real, code in sorted(anon.engine_map.items(), key=lambda x: x[1]):
            key_md.append(f"| {code} | {real} |")
        args.key.write_text("\n".join(key_md) + "\n")
        print(f"Wrote deanonymization key: {args.key}")


if __name__ == "__main__":
    main()
