"""Core budgets: pin a process to `n` performance cores, cap every library thread pool, measure
the CPU the process tree actually used, and run each budget in its own process (D-030, D-032).

- Linux: `sched_setaffinity` to the first `n` allowed CPUs. Threads and child processes (Qdrant,
  Postgres, Rust binaries) inherit it, so the kernel enforces the budget.
- macOS (Apple Silicon): no affinity API. The main thread gets QoS USER_INTERACTIVE (threads
  inherit it), so with `n <=` the P-core count every thread prefers P cores. Nothing enforces
  `n`: every pool is capped through `THREAD_VARS`, and `CoreBudget` measures the tree's CPU use.

Process-wide pools (rayon's global pool, OpenMP, `zvec.init`, BLAS) are sized once per process,
so two budgets in one process would share the first one's pools: `isolate` runs one child per
budget. This file only imports the standard library at module level (`psutil` lazily), because
`start_monitor` runs it as a script.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import select
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any

_QOS = {"interactive": 0x21, "initiated": 0x19, "default": 0x15, "utility": 0x11, "background": 0x09}

# Thread-pool knobs read at start-up by the libraries the benchmarks load (rayon: ultrafine,
# lancedb/lance via LANCE_CPU_THREADS, tokio; OpenMP: faiss, pdx; BLAS: numpy).
THREAD_VARS = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LANCE_CPU_THREADS",
    "TOKIO_WORKER_THREADS",
    "CARGO_BUILD_JOBS",  # a `cargo run` inside a pinned run compiles within the budget too
)
BUDGET_ENV = "ULTRAFINE_CORE_BUDGET"  # set in a pinned process; children skip a second monitor
_MONITOR_PID: int | None = None


def perf_cores() -> int | None:
    """P-core count on macOS (`hw.perflevel0.logicalcpu`), else `None`."""
    if platform.system() != "Darwin":
        return None
    out = subprocess.run(
        ["sysctl", "-n", "hw.perflevel0.logicalcpu"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return int(out) if out.isdigit() else None


def max_cores() -> int:
    """Unrestricted performance-core budget, detected before `pin_cores` lowers affinity."""
    env = os.environ.get("ULTRAFINE_MAX_CORES", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    if platform.system() == "Darwin":
        return perf_cores() or os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def pin_cores(n: int, qos: str = "interactive") -> str:
    """Restrict this process to `n` worker threads on performance cores; a one-line description.
    Raises `SystemExit` when `n` exceeds the P cores (macOS) or allowed CPUs (Linux)."""
    os.environ.setdefault("ULTRAFINE_MAX_CORES", str(max_cores()))
    for v in THREAD_VARS:
        os.environ[v] = str(n)
    if platform.system() == "Darwin":
        p = perf_cores()
        if qos == "interactive" and p is not None and n > p:
            raise SystemExit(f"--cores {n} > {p} P cores: E cores would join, not apples to apples")
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        rc = lib.pthread_set_qos_class_self_np(ctypes.c_uint(_QOS[qos]), ctypes.c_int(0))
        if rc != 0:
            raise OSError(rc, "pthread_set_qos_class_self_np failed")
        # macOS has no affinity, so QoS does not cap a process at n cores. Lance decodes on its IO
        # pool (default size independent of LANCE_CPU_THREADS): LanceDB Flat + prefilter measured
        # 5.8 cores at n = 4 without this. Linux keeps the default; sched_setaffinity bounds it.
        os.environ["LANCE_IO_THREADS"] = str(n)
        return f"macOS: {n} threads at QoS {qos} ({p} P cores)"
    if sys.platform != "linux":
        raise SystemExit(f"core pinning not supported on {sys.platform}")
    cpus = sorted(os.sched_getaffinity(0))
    if n > len(cpus):
        raise SystemExit(f"--cores {n} > {len(cpus)} allowed CPUs")
    os.sched_setaffinity(0, set(cpus[:n]))
    return f"Linux: {n} threads pinned to CPUs {cpus[:n]}"


def budget(n: int) -> str:
    """`pin_cores(n)` and, in the root of a budgeted tree, start the `CoreBudget` monitor."""
    desc = pin_cores(n)
    # A process inside a budgeted tree (an `isolate` child, a multiprocessing worker) is sampled
    # by the root's monitor: no second report.
    if not os.environ.get(BUDGET_ENV):
        os.environ[BUDGET_ENV] = str(n)
        print(f"[cores] {desc}", file=sys.stderr, flush=True)
        start_monitor(n)
    return desc


def cores_from_argv(default: int = 4) -> tuple[int, str]:
    """Parse and remove `--cores N` from `sys.argv`, then `budget(N)`; `(N, description)`."""
    n = default
    if "--cores" in sys.argv:
        i = sys.argv.index("--cores")
        n = int(sys.argv[i + 1])
        del sys.argv[i : i + 2]
    return n, budget(n)


def isolate(argv: Sequence[str], cores: Sequence[int]) -> int:
    """Run `argv --cores N` once per `N` in `cores`, each a fresh interpreter (fresh thread pools),
    in order; returns the first non-zero exit code, else 0. The parent pins nothing."""
    rc = 0
    for n in cores:
        env = {k: v for k, v in os.environ.items() if k != BUDGET_ENV}
        r = subprocess.run([sys.executable, *argv, "--cores", str(n)], env=env, check=False).returncode
        rc = rc or r
    return rc


def tree_cpu_s() -> float:
    """User + system CPU seconds of this process and its descendants (servers it started),
    excluding the `CoreBudget` monitor. On Linux a descendant that exited counts once its parent
    has waited for it (`cutime`): Postgres starts its parallel workers per query. psutil reports
    no child time on macOS, so such workers are missed there."""
    import psutil

    me = psutil.Process()
    total = 0.0
    for p in [me, *me.children(recursive=True)]:
        if p.pid == _MONITOR_PID:
            continue
        try:
            t = p.cpu_times()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        total += _with_reaped(t)
    return total


def _with_reaped(t: Any) -> float:
    """CPU seconds in a psutil `cpu_times`, plus those of the children the process has waited for."""
    return float(t.user + t.system + getattr(t, "children_user", 0.0) + getattr(t, "children_system", 0.0))


class CoreBudget:
    """Samples the CPU use of process `root` and all its descendants (excluding the sampler)."""

    def __init__(self, n: int, root: int, interval: float = 1.0) -> None:
        import psutil

        self.n, self.root, self.interval = n, psutil.Process(root), interval
        self.me = os.getpid()
        self.total: float | None = None
        self.threads: dict[str, int] = {}
        self.peak, self.t_peak, self.over, self.windows = 0.0, 0.0, 0, 0
        self.t0 = time.monotonic()

    def tick(self, dt: float) -> None:
        import psutil

        total = 0.0
        try:
            procs = [self.root, *self.root.children(recursive=True)]
        except psutil.NoSuchProcess:
            return
        for p in procs:
            if p.pid == self.me:
                continue
            try:
                with p.oneshot():
                    t = p.cpu_times()
                    cpu, nthr, name = _with_reaped(t), int(p.num_threads()), str(p.name())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            total += cpu
            key = "main" if p.pid == self.root.pid else name
            self.threads[key] = max(self.threads.get(key, 0), nthr)
        # A reaped child's time moves to its parent, so only the tree's total can be differenced.
        util = 0.0 if self.total is None else max(0.0, total - self.total) / dt
        self.total = total
        self.windows += 1
        if util > self.peak:
            self.peak, self.t_peak = util, time.monotonic() - self.t0
        if util > self.n + 0.3:
            self.over += 1

    def report(self) -> str:
        if self.windows == 0:
            return f"[cores] budget {self.n}: run shorter than one 1-s window, not sampled"
        verdict = "ok" if self.over == 0 else f"OVER BUDGET in {self.over} of {self.windows} windows"
        thr = ", ".join(f"{k} {v}" for k, v in sorted(self.threads.items()))
        return (
            f"[cores] budget {self.n}: peak {self.peak:.2f} cores at t={self.t_peak:.0f}s "
            f"(1-s windows, whole process tree) -> {verdict}; max threads: {thr}"
        )


def _monitor(n: int, root: int) -> None:
    """Sampler process: runs until its stdin closes (the parent exited), then prints the report."""
    b = CoreBudget(n, root)
    b.tick(1.0)  # baseline: deltas start here
    b.peak, b.over, b.windows = 0.0, 0, 0
    last = time.monotonic()
    while True:
        r, _, _ = select.select([sys.stdin], [], [], b.interval)
        now = time.monotonic()
        if now - last >= 0.5:
            b.tick(now - last)
            last = now
        if r and not os.read(sys.stdin.fileno(), 1):
            break
    print(b.report(), file=sys.stderr, flush=True)


def start_monitor(n: int) -> None:
    """Start the sampler process for this process tree; its report prints when we exit."""
    global _MONITOR_PID
    mon = subprocess.Popen(
        # A module run from bench/: as a script, harness/ joins sys.path and harness/types.py shadows stdlib `types`.
        [sys.executable, "-m", "harness.cores", "--monitor", str(n), str(os.getpid())],
        stdin=subprocess.PIPE, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    _MONITOR_PID = mon.pid

    def stop() -> None:
        if mon.stdin is not None:
            mon.stdin.close()
        mon.wait(timeout=10)

    atexit.register(stop)


if __name__ == "__main__" and sys.argv[1:2] == ["--monitor"]:
    _monitor(int(sys.argv[2]), int(sys.argv[3]))
