"""Shared benchmark harness: core budgets, grading, provenance, the timing loop, engine adapters.

Every suite runs engines through `runner.measure`, which owns the timer boundaries, the untimed
warmup, CPU accounting and grading; `adapters/` own each engine's build, readiness and request
rules. Import `harness.cores` and pin (`cores_from_argv` or `pin_cores`) before importing an
engine: thread pools read their size from the environment at first use.
"""
