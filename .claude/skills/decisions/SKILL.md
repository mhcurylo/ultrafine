---
name: decisions
description: Record, update or look up architecture/product decisions in DECISIONS.md (one-file MADR-lite log). Use when something is decided, parked, killed, reversed or deliberately deviates from an RFC; when a roadmap kill test fires; when a handover or RFC explains a choice that should outlive it; or before re-proposing an idea (check whether it was already rejected and what would revive it).
---

# DECISIONS.md — one-file MADR-lite

All decisions live in `DECISIONS.md` at the repo root (next to the roadmap and RFCs). One file,
short entries. Never create per-decision files: they become doc bloat and drift.

## Before proposing anything

`grep -n -i '<topic>' DECISIONS.md`. If an entry rejected or parked it, do not re-propose it
unless its **Revive if** condition now holds; say which one and why.

## Entry format (5–15 lines, newest at the bottom, ids never reused)

```markdown
## D-NNN <Short title: the decision, not the problem> — <status>, YYYY-MM-DD
**Context:** 1–2 lines: the forcing problem or question.
**Decision:** what we do (imperative, concrete: names of types, flags, files).
**Why:** the deciding reasons — measurements, proofs, constraints. Numbers beat adjectives.
**Rejected:** alternative — one-line reason; alternative — reason.
**Revive if:** the observable condition that would reopen this (a benchmark result, a user
request, a dependency change). "Never" only for hard guardrails.
**Refs:** commit hashes, RFC §, roadmap item, Lean gate, bench script.
```

Status: `accepted` | `parked` | `killed` | `superseded by D-NNN`. Drop **Context** if the
title says it all. Dates are absolute (convert "yesterday" etc.).

## Rules

- **Decided, not done.** Record choices with real alternatives. Implementation logs belong in
  the roadmap; code structure belongs in the code.
- **Edit status in place, keep history.** Reversals get a new entry; the old one becomes
  `superseded by D-NNN` with its text unchanged.
- **Unknowns stay unknown.** When recovering decisions from old notes, write what the source
  says and mark gaps `(not recorded)`; never invent a rationale or a rejected alternative.
  Cite the source in **Refs** (e.g. `../handover-3.md`).
- **Roadmap and RFCs point here** (`see D-NNN`) instead of repeating the rationale.
- If the user explains a reason in chat, it goes into the entry in their terms.

## File header (create once if missing)

```markdown
# Decisions

One-file decision log (MADR-lite). Format and rules: `.claude/skills/decisions/SKILL.md`.
Grep before proposing; respect **Revive if**.
```
