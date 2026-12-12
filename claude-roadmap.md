# `claude-roadmap.md`: what we do next

Living plan. One step at a time on `main`: kill test first, build, review, commit. The outcome
(and anything decided, killed or tabled on the way) is appended to [`DECISIONS.md`](DECISIONS.md);
this file only holds the queue (principles are in [`AGENT.md`](AGENT.md)). History lives in git and `DECISIONS.md`.

## Queue

1. **D-032: every benchmark takes `--cores`** and pins to real cores (4 on dev, 2 in CI).
2. **D-033: Qdrant Edge, pgvector, real SPLADE sparse/hybrid baseline**; drop hnswlib.
