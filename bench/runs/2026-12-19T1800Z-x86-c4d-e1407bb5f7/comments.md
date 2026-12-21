# 2026-12-19T1800Z-x86-c4d-e1407bb5f7

Probe `idle-2e09677` (amd c4d, 4 physical cores): `tenant_load` only, `--min-docs inline,inline+idle3`.
The tree shipped is e1407bb; `inline` there is the fixed gate (82fdd51: single queries never fan out,
batch waves keep the 8192 rule). Compare rows only within this run: at 95% mixed load unfiltered p50
differs up to 4x from `2026-12-19T1733Z-x86-c4d-d7a1d6e7a4` on the same filtered path (random 4096).
