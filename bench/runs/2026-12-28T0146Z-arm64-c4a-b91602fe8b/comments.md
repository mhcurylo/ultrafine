# 2026-12-28T0146Z-arm64-c4a-b91602fe8b

Fleet `rc050`, published 0.5.0-rc.1 wheel and crates, bench code `b91602f`, c4a-standard-8
(Axion, Neoverse V2, 8 cores), europe-west1-b. Passes t = 8, 4, 1.

- 0 `!! FAILED` steps; 14/14 `[cores] budget ... -> ok` lines.
- FAISS Flat evaluates its filter over a numpy column inside the timer. Its filtered cells cannot be compared with runs before `3d20914`.
