"""Pin a benchmark process to `n` "real" (performance) cores, the same way on every machine.

Call `pin_cores(n)` before `ultrafine_vec` is imported: it sets `RAYON_NUM_THREADS = n`, and
the rayon pool is created later from this (main) thread.

- **Linux:** `sched_setaffinity` to the first `n` allowed CPUs (inherited by every thread).
- **macOS (Apple Silicon):** there is no core-affinity API (affinity tags are ignored), so the
  main thread is raised to QoS `USER_INTERACTIVE`. Threads it creates inherit that QoS, and the
  scheduler places them on P cores first. With `n <=` the P-core count
  (`sysctl hw.perflevel0.logicalcpu`) all workers then run on P cores. `qos="utility"` does
  the opposite (E cores), which `bench/check_cores.py` uses to verify the placement by timing.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess

_QOS = {"interactive": 0x21, "initiated": 0x19, "default": 0x15, "utility": 0x11, "background": 0x09}


def perf_cores() -> int | None:
    """P-core count on macOS (`hw.perflevel0.logicalcpu`), else `None`."""
    if platform.system() != "Darwin":
        return None
    out = subprocess.run(
        ["sysctl", "-n", "hw.perflevel0.logicalcpu"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return int(out) if out.isdigit() else None


def pin_cores(n: int, qos: str = "interactive") -> str:
    """Restrict this process to `n` worker threads on real cores; returns a one-line description."""
    os.environ["RAYON_NUM_THREADS"] = str(n)
    if platform.system() == "Darwin":
        p = perf_cores()
        if qos == "interactive" and p is not None and n > p:
            raise SystemExit(f"--threads {n} > {p} P cores: E cores would join, not apples to apples")
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        rc = lib.pthread_set_qos_class_self_np(ctypes.c_uint(_QOS[qos]), ctypes.c_int(0))
        if rc != 0:
            raise OSError(rc, "pthread_set_qos_class_self_np failed")
        return f"macOS: {n} threads at QoS {qos} ({p} P cores)"
    cpus = sorted(os.sched_getaffinity(0))
    if n > len(cpus):
        raise SystemExit(f"--threads {n} > {len(cpus)} allowed CPUs")
    os.sched_setaffinity(0, set(cpus[:n]))
    return f"Linux: {n} threads pinned to CPUs {cpus[:n]}"
