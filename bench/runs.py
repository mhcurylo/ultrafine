"""Archive Stage 4 runs into bench/runs/ and report which benches are stale.

  python3 bench/runs.py archive <run dir> <arch>   # e.g. bench/cache/cloud/arm-8/stage4 arm64-c4a
  python3 bench/runs.py stale <arch>               # benches whose latest <arch> run no longer matches HEAD

A run directory is bench/runs/<UTC start>-<arch>-<commit>/ with manifest.json:
  {bench file: {"steps", "sources", "ultrafine": {"commit", "version", "dirty"}, "competitors": [{"name", "version"}]}}
"sources" are the bench file and the local bench modules it imports. A bench is stale when git
shows a change to one of its sources between the run's commit and HEAD, or a competitor version
differs at HEAD. comments.md holds the notes on the run (irregularities, failed steps).
Standard library only.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "bench" / "runs"
# import name -> uv.lock package, for imports whose names differ
ALIASES = {"faiss": "faiss-cpu", "mem0": "mem0ai", "llama_index": "llama-index-core", "psycopg": "psycopg", "qdrant_edge": "qdrant-edge-py"}
NOT_COMPETITORS = {"numpy", "psutil", "matplotlib", "h5py", "pyarrow", "torch", "transformers", "huggingface-hub",
                   "ultrafine-vec", "qdrant-client"}  # qdrant-client: reported with the server below
SERVERS = {"start_qdrant": "qdrant", "postgres": "postgres"}  # marker in source -> server name in versions


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def show(commit: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def _imported(p: str, src: str) -> list[str]:
    """Candidate bench/ files for the imports in `src` (file `p`), absolute and relative; a
    `from pkg import name` also tries `name` as a submodule. Paths that do not exist are skipped."""
    out = []
    for frm, names, imp in re.findall(r"^\s*(?:from (\.*[\w.]*) import \(?([\w, ]+)|import ([\w.]+))", src, re.M):
        mod = frm or imp
        dots = len(mod) - len(mod.lstrip("."))
        if dots:
            base = p.rsplit("/", dots)[0]
            parts = [x for x in mod[dots:].split(".") if x]
            stem = "/".join([base, *parts])
        else:
            stem = "bench/" + mod.replace(".", "/")
        out += [f"{stem}.py", f"{stem}/__init__.py"]
        out += [f"{stem}/{n.split()[0]}.py" for n in names.split(",") if n.strip()]  # "name as alias"
    return out


def sources(commit: str, path: str) -> dict[str, str]:
    """`path` and the bench/ modules it imports (flat scripts, `harness`, `suites`), transitively."""
    out: dict[str, str] = {}
    todo = [path]
    while todo:
        p = todo.pop()
        if p in out or (src := show(commit, p)) is None:
            continue
        out[p] = src
        todo += _imported(p, src)
    return out


def lock_versions(commit: str) -> dict[str, str]:
    lock = show(commit, "bench/uv.lock") or ""
    return dict(re.findall(r'^name = "([^"]+)"\nversion = "([^"]+)"', lock, re.M))


def server_versions(run: Path) -> dict[str, str]:
    text = "".join((run / f).read_text(errors="replace") for f in ("versions.txt", "run.log") if (run / f).exists())
    out = {}
    if m := re.search(r"^qdrant (\d[\w.]*)", text, re.M):
        out["qdrant"] = m.group(1)
    if m := re.search(r"^postgres \(PostgreSQL\) (\S+)", text, re.M):
        out["postgres"] = m.group(1)
    return out


def steps(commit: str) -> dict[str, str]:
    """Stage 4 step name -> bench file, from run_stage4.sh at `commit`."""
    sh = show(commit, "bench/cloud/run_stage4.sh") or ""
    files = git("ls-tree", "-r", "--name-only", commit).split()
    out = {}
    for name, rest in re.findall(r'^\s*step "\$t" (\w+) (.*)$', sh, re.M):
        py = [f for f in re.findall(r"bench/\w+\.py", rest) if f != "bench/run_pinned.py"]
        if suite := re.search(r"bench/run\.py (\w+)", rest):
            py = [f"bench/suites/{suite.group(1)}.py"]
        ex = re.findall(r"examples/(\w+)", rest)
        rb = re.findall(r"bench/rig-bench/target/release/(\w+)", rest)
        if py:
            out[name] = py[0]
        elif ex:
            out[name] = next((f for f in files if f.endswith(f"examples/{ex[0]}.rs")), "")
        elif rb:
            bin_rs = f"bench/rig-bench/src/bin/{rb[0]}.rs"
            out[name] = bin_rs if bin_rs in files else ("bench/rig-bench/src/main.rs" if "bench/rig-bench/src/main.rs" in files else "")
        else:
            out[name] = ""
    return out


def bench_entry(commit: str, path: str, servers: dict[str, str]) -> dict:
    srcs = sources(commit, path)
    text = "".join(srcs.values())
    lock = lock_versions(commit)
    comps = []
    for m in sorted(set(re.findall(r"^\s*(?:from|import) ([A-Za-z_0-9]+)", text, re.M))):
        pkg = ALIASES.get(m, m.replace("_", "-"))
        if pkg in lock and pkg not in NOT_COMPETITORS:
            comps.append({"name": pkg, "version": lock[pkg]})
    if "qdrant_client" in text:
        comps.append({"name": "qdrant-client", "version": lock.get("qdrant-client", "?")})
    for marker, server in SERVERS.items():
        if marker in text and server in servers:
            comps.append({"name": f"{server} (server)", "version": servers[server]})
    version = re.search(r'^version = "([^"]+)"', show(commit, "Cargo.toml") or "", re.M) or re.search(
        r'^version = "([^"]+)"', show(commit, "rust/Cargo.toml") or "", re.M
    )
    return {"sources": sorted(srcs), "ultrafine": {"commit": commit, "version": version.group(1) if version else "?"},
            "competitors": comps}


def archive(src: Path, arch: str) -> None:
    commit = [ln for ln in (src / "machine.txt").read_text().split() if re.fullmatch(r"[0-9a-f]{40,64}", ln)][-1]
    started = dt.datetime.fromtimestamp((src / "machine.txt").stat().st_mtime, dt.timezone.utc)
    dst = RUNS / f"{started:%Y-%m-%dT%H%MZ}-{arch}-{commit[:10]}"
    shutil.copytree(src, dst, dirs_exist_ok=True)
    ran = {p.stem for p in dst.glob("t*/*.log")}
    servers = server_versions(dst)
    vt = (dst / "versions.txt").read_text() if (dst / "versions.txt").exists() else ""
    dirty = re.search(r"^dirty: (\d+)", vt, re.M)
    manifest: dict[str, dict] = {}
    for name, path in steps(commit).items():
        if name in ran and path:
            e = manifest.setdefault(path, {**bench_entry(commit, path, servers), "steps": []})
            e["ultrafine"]["dirty"] = None if dirty is None else int(dirty.group(1)) > 0
            e["steps"].append(name)
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if not (dst / "comments.md").exists():
        (dst / "comments.md").write_text(f"# {dst.name}\n\nNo irregularities noted.\n")
    print(dst.relative_to(ROOT))


def stale(arch: str) -> None:
    head = git("rev-parse", "HEAD").strip()
    latest: dict[str, tuple[str, dict]] = {}
    for run in sorted(RUNS.glob(f"*-{arch}-*")):
        for path, e in json.loads((run / "manifest.json").read_text()).items():
            latest[path] = (run.name, e)  # sorted by start time: the last one wins
    for path, (run, e) in sorted(latest.items()):
        now = bench_entry(head, path, {c["name"].split()[0]: c["version"] for c in e["competitors"] if "(server)" in c["name"]})
        why = []
        changed = git("diff", "--name-only", e["ultrafine"]["commit"], "HEAD", "--", *e["sources"]).split()
        if changed:
            why.append("changed: " + ", ".join(changed))
        old = {c["name"]: c["version"] for c in e["competitors"]}
        why += [f"{c['name']} {old.get(c['name'])} -> {c['version']}" for c in now["competitors"]
                if c["name"] in old and old[c["name"]] != c["version"]]
        print(f"{'STALE' if why else 'ok   '}  {path:<45} {run}  {'; '.join(why)}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["archive"] and len(sys.argv) == 4:
        archive(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1:2] == ["stale"] and len(sys.argv) == 3:
        stale(sys.argv[2])
    else:
        sys.exit(__doc__)
