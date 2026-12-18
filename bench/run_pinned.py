"""Run any command (Rust benches and examples, cargo, a server) inside a pinned core budget.

    bench/.venv/bin/python bench/run_pinned.py --cores 4 -- cargo bench --bench microbench
    bench/.venv/bin/python bench/run_pinned.py --cores 2 -- target/release/examples/sparse_bench 100000

The child inherits the pin (Linux: CPU affinity; macOS: QoS USER_INTERACTIVE, the default for an
unclamped process) and the thread caps (`RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, ...), and
`CoreBudget` reports the whole tree's peak CPU use at exit. The exit code is the child's.
"""

from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness.cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()

if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit(__doc__)
    sys.exit(subprocess.run(cmd).returncode)
