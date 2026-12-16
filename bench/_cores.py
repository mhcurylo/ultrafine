"""Pin a benchmark (and every competitor it runs) to `n` "real" (performance) cores, and check
that the whole process tree stayed inside that budget (D-030, D-032).

Every timing script starts with

    from _cores import cores_from_argv
    CORES, CORES_DESC = cores_from_argv()   # parses and removes `--cores N` (default 4)

before any engine or competitor import, then sizes every thread pool from `CORES`.

- **Linux:** `sched_setaffinity` to the first `n` allowed CPUs. Threads and child processes
  (Qdrant, Postgres, Rust binaries) inherit it, so the budget is enforced by the kernel.
- **macOS (Apple Silicon):** there is no core-affinity API. The main thread gets QoS
  `USER_INTERACTIVE` (threads inherit it; a process launched without a clamp also starts
  there), so with `n <=` the P-core count every thread prefers P cores. Nothing *enforces* `n`,
  so every pool is capped through `THREAD_VARS` / per-library knobs, and `CoreBudget` measures
  the tree's CPU use to prove that no library spawned more busy threads than `n`.

A separate monitor process (`CoreBudget`, so it never competes for the benchmark's GIL) samples
the CPU time of the benchmark and all its descendants once a second with `psutil` and, when the benchmark exits, prints the peak 1-s utilisation in cores and the peak
thread count per process (stderr, so stdout stays parseable). A peak above `n + 0.3` is
printed as OVER BUDGET.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import subprocess
import sys
import time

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


def perf_cores() -> int | None:
    """P-core count on macOS (`hw.perflevel0.logicalcpu`), else `None`."""
    if platform.system() != "Darwin":
        return None
    out = subprocess.run(
        ["sysctl", "-n", "hw.perflevel0.logicalcpu"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return int(out) if out.isdigit() else None


def max_cores() -> int:
    """Unrestricted performance-core budget detected before `pin_cores` lowers affinity."""
    env = os.environ.get("ULTRAFINE_MAX_CORES", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    if platform.system() == "Darwin":
        return perf_cores() or os.cpu_count() or 1
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def pin_cores(n: int, qos: str = "interactive") -> str:
    """Restrict this process to `n` worker threads on real cores; returns a one-line description."""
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
        return f"macOS: {n} threads at QoS {qos} ({p} P cores)"
    cpus = sorted(os.sched_getaffinity(0))
    if n > len(cpus):
        raise SystemExit(f"--cores {n} > {len(cpus)} allowed CPUs")
    os.sched_setaffinity(0, set(cpus[:n]))
    return f"Linux: {n} threads pinned to CPUs {cpus[:n]}"


def cores_from_argv(default: int = 4) -> tuple[int, str]:
    """Parse and remove `--cores N` from `sys.argv`, pin, start a `CoreBudget`; `(n, description)`."""
    n = default
    if "--cores" in sys.argv:
        i = sys.argv.index("--cores")
        n = int(sys.argv[i + 1])
        del sys.argv[i : i + 2]
    desc = pin_cores(n)
    # A process already inside a budgeted tree (a `--cores` worker or a multiprocessing child that
    # re-runs the script's top level) is sampled by the root's monitor: no second report.
    if os.environ.get("ULTRAFINE_CORE_BUDGET"):
        return n, desc
    os.environ["ULTRAFINE_CORE_BUDGET"] = str(n)
    print(f"[cores] {desc}", file=sys.stderr, flush=True)
    start_monitor(n)
    return n, desc


def qdrant_env(n: int, base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a Qdrant server inside an `n`-core budget (search, optimizer, HTTP workers)."""
    env = dict(os.environ if base is None else base)
    # Background indexing runs while the client is still sending points: leave it one core.
    bg = str(max(1, n - 1))
    env.update(
        {
            "QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS": str(n),
            "QDRANT__STORAGE__PERFORMANCE__MAX_OPTIMIZATION_THREADS": bg,
            "QDRANT__STORAGE__PERFORMANCE__OPTIMIZER_CPU_BUDGET": bg,
            "QDRANT__SERVICE__MAX_WORKERS": str(n),
            "QDRANT__TELEMETRY_DISABLED": "true",
        }
    )
    return env


# --- process-tree CPU accounting (psutil) -----------------------------------------------------


class CoreBudget:
    """Samples the CPU use of process `root` and all its descendants (excluding the sampler)."""

    def __init__(self, n: int, root: int, interval: float = 1.0) -> None:
        import psutil

        self.n, self.root, self.interval = n, psutil.Process(root), interval
        self.me = os.getpid()
        self.cpu: dict[int, float] = {}
        self.threads: dict[str, int] = {}
        self.peak, self.t_peak, self.over, self.windows = 0.0, 0.0, 0, 0
        self.t0 = time.monotonic()

    def tick(self, dt: float) -> None:
        import psutil

        delta = 0.0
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
                    cpu, nthr, name = t.user + t.system, p.num_threads(), p.name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            delta += cpu - self.cpu.get(p.pid, 0.0 if p.pid != self.root.pid else cpu)
            self.cpu[p.pid] = cpu
            key = "main" if p.pid == self.root.pid else name
            self.threads[key] = max(self.threads.get(key, 0), nthr)
        util = delta / dt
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
    import select

    b = CoreBudget(n, root)
    b.tick(1.0)  # baseline (counts nothing: deltas start here)
    b.peak, b.over, b.windows = 0.0, 0, 0
    last = time.monotonic()
    while True:
        r, _, _ = select.select([sys.stdin], [], [], b.interval)
        now = time.monotonic()
        if now - last >= 0.5:
            b.tick(now - last)
            last = now
        if r and not sys.stdin.buffer.read1(1):
            break
    print(b.report(), file=sys.stderr, flush=True)


def start_monitor(n: int) -> None:
    """Start the sampler process for this process tree; its report prints when we exit."""
    mon = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--monitor", str(n), str(os.getpid())],
        stdin=subprocess.PIPE,
    )

    def stop() -> None:
        mon.stdin.close()
        mon.wait(timeout=10)

    atexit.register(stop)


if __name__ == "__main__" and sys.argv[1:2] == ["--monitor"]:
    _monitor(int(sys.argv[2]), int(sys.argv[3]))
