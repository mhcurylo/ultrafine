"""Command-line tools: ``python -m ultrafine_vec inspect DIR [--verify] [--json] [--at-seq N]``.

``inspect`` opens the store read-only (shared lock, never modifies the directory) and prints
its ``stats()`` and metadata; ``--verify`` adds the offline integrity scan (``verify_dir``,
which also works on stores too damaged to open). Exit status: ``0`` OK, ``1`` integrity
problems found, ``2`` the store could not be opened or inspected.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import TextIO

from ._native import UltrafineError, VerifiedStore

_STAT_ROWS = (
    ("count", "live records"),
    ("tombstones", "tombstones"),
    ("expired_unpurged", "expired, unpurged"),
    ("ttl_records", "records with TTL"),
    ("total_slots", "slots"),
    ("dim", "dim"),
    ("metric", "metric"),
    ("gen_id", "generation"),
    ("last_seq", "last seq"),
    ("wal_ops", "WAL ops"),
    ("wal_bytes", "WAL bytes"),
    ("quantized_ram_bytes", "INT8 index RAM bytes"),
    ("exact_store_bytes", "INT16 exact bytes"),
    ("payload_disk_bytes", "payload disk bytes"),
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ultrafine_vec")
    sub = p.add_subparsers(dest="command", required=True)
    ins = sub.add_parser("inspect", help="summarize (and optionally verify) a persisted store")
    ins.add_argument("dir", help="store directory")
    ins.add_argument("--verify", action="store_true", help="run the offline integrity scan")
    ins.add_argument("--json", action="store_true", help="print one JSON object")
    ins.add_argument("--at-seq", type=int, default=None, help="point-in-time view at seq N")
    return p


def inspect(
    path: str, *, verify: bool, as_json: bool, at_seq: int | None, out: TextIO
) -> int:
    """Print a store summary to ``out``; returns the process exit status."""
    result: dict[str, object] = {"path": path}
    status = 0
    if verify:
        try:
            report = VerifiedStore.verify_dir(path)
        except (UltrafineError, OSError) as e:
            result["verify_error"] = str(e)
            status = 2
        else:
            result["verify"] = report
            status = 0 if report["ok"] else 1
    try:
        with VerifiedStore.open_readonly(path, at_seq=at_seq) as store:
            result["stats"] = store.stats()
            result["metadata"] = store.metadata
    except (UltrafineError, OSError) as e:
        result["error"] = str(e)
        status = status or 2  # a failed verify (1) explains the open failure better
    if as_json:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")
        return status
    out.write(f"store {path}\n")
    if "error" in result:
        out.write(f"  error: {result['error']}\n")
    if "stats" in result:
        stats = result["stats"]
        assert isinstance(stats, dict)
        for key, label in _STAT_ROWS:
            out.write(f"  {label:<22} {stats[key]}\n")
        for field, kind in sorted(stats["indexed_fields"].items()):
            out.write(f"  index {field:<16} {kind}\n")
        metadata = result["metadata"]
        assert isinstance(metadata, dict)
        for k, v in sorted(metadata.items()):
            out.write(f"  meta {k:<17} {v}\n")
    if "verify_error" in result:
        out.write(f"  verify error: {result['verify_error']}\n")
    if "verify" in result:
        rep = result["verify"]
        assert isinstance(rep, dict)
        out.write(
            f"  verify {'OK' if rep['ok'] else 'FAILED'}: {rep['wal_frames']} WAL frames, "
            f"{rep['payload_frames_checked']} payload frames, {rep['blocks_checked']} blocks\n"
        )
        for c in rep["checks"]:
            if c["status"] != "ok":
                detail = f" ({c['detail']})" if c["detail"] else ""
                out.write(f"    {c['status']:<9} {c['file']}{detail}\n")
    return status


def main(argv: list[str] | None = None, out: TextIO | None = None) -> int:
    args = _parser().parse_args(argv)
    # `inspect` is the only command (argparse enforces `required=True`).
    return inspect(
        args.dir,
        verify=args.verify,
        as_json=args.json,
        at_seq=args.at_seq,
        out=out if out is not None else sys.stdout,
    )


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess in tests
    raise SystemExit(main())
