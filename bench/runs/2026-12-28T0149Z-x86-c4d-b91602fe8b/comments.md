# 2026-12-28T0149Z-x86-c4d-b91602fe8b

Fleet `rc050`, published 0.5.0-rc.1 wheel and crates, bench code `b91602f`, c4d-standard-8
(EPYC 9B45, 4 cores, SMT off), europe-west4-a. Passes t = 4, 1.

- 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines.
- FAISS Flat evaluates its filter over a numpy column inside the timer. Its filtered cells cannot be compared with runs before `3d20914`.
