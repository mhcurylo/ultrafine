# 2026-12-28T0330Z-x86-c4-b91602fe8b

Fleet `rc050`, published 0.5.0-rc.1 wheel and crates, bench code `b91602f`, c4-standard-8
(Xeon Platinum 8581C, 4 cores, SMT off), europe-west4-a. Passes t = 4, 1.

- 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines.
- FAISS Flat evaluates its filter over a numpy column inside the timer. Its filtered cells cannot be compared with runs before `3d20914`.
