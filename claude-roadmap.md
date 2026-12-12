# `claude-roadmap.md`: what we do next

Living plan. One step at a time on `main`: kill test first, build, review, commit. The outcome
(and anything decided, killed or tabled on the way) is appended to [`DECISIONS.md`](DECISIONS.md);
this file only holds the principles and the queue. History lives in git and `DECISIONS.md`.

## Principles

1. **Integers are the source of truth.** Floats only where they can weaken pruning, never where they can change an answer (D-022).
2. **Every pruning trick has an integer bound**, proved zero-axiom in Lean and differentially tested against `ultrafine-guard` (D-002, D-011).
3. **Measure before building.** Research items carry a cheap kill test run first (D-014).
4. **No background threads** until a benchmark demands them (D-026).
5. **Performance over coverage** (D-028).

## Queue

1. **D-032: every benchmark takes `--cores`** and pins to real cores (4 on dev, 2 in CI).
2. **D-033: Qdrant Edge, pgvector, real SPLADE sparse/hybrid baseline**; drop hnswlib.
