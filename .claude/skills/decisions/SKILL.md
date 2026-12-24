---
name: decisions
description: Append to or consult DECISIONS.md, the project's append-only decision log (MADR-lite, one file). Use when something is decided, implemented, accepted as a TODO, proposed, tabled, killed by a kill test or prototype, or rejected after deliberation; before deleting a handover / RFC / plan whose choices should outlive it; or before proposing an idea (check whether it was already rejected and what would revive it).
---

# DECISIONS.md: append-only decision log

`DECISIONS.md` (repo root) is the project's long-term memory. Implementation docs (handovers,
RFCs, progress logs) get deleted; forgetting is deliberate. Only what should change a future
choice survives here, succinctly.

## What gets an entry (six statuses)

- **IMPLEMENTED**: decided and built; a choice with real alternatives that shaped the project.
- **ACCEPTED**: decided, not built yet (the TODO list).
- **TABLED**: parked on purpose, with the condition that would bring it back.
- **KILLED**: killed after hard work (a kill test, a prototype).
- **REJECTED**: killed after deliberation.
- **PROPOSED**: on the table, not decided; needs the user.

Not: implementation details, how something was built, numbers that do not decide anything,
small TODOs, or temporary working rules that expire on their own (e.g. "no format
compatibility until we release"); those belong in agent memory.

## Before proposing anything

`grep -n -i '<topic>' DECISIONS.md`. If an entry killed, rejected or tabled it, do not re-propose it
unless its **Revive if** condition now holds; say which one and why.

## Entry format (5–12 lines)

```markdown
## D-NNN <STATUS>: <the decision, not the problem> (YYYY-MM-DD)
**Decision:** what we do or don't do, concretely.
**Why:** the deciding reasons. Numbers beat adjectives.
**Rejected:** alternative, with a one-line reason; another alternative, with its reason.
**Revive if:** the observable condition that reopens it ("never" only for hard guardrails).
**Refs:** commits, branches, scripts, Lean modules (things that still exist).
```

Drop lines that do not apply (ACCEPTED / PROPOSED often need only Decision and Refs). Use absolute dates.

## Rules

- **Append-only.** Never edit or delete an entry. The one exception is the newest entry, while it
  is only on your worktree and you wrote it: correct a mistake there in place. A status change (ACCEPTED → IMPLEMENTED,
  PROPOSED → REJECTED / KILLED, a revived TABLED idea, a change of mind) is a new entry whose
  first line is `Supersedes D-NNN`, `Closes D-NNN` or `Amends D-NNN`. Ids grow by one and are
  never reused.
- **Unknowns stay unknown.** Write `(not recorded)` instead of inventing a reason or an
  alternative. A reason the user gives in chat goes in, in their terms.
- **A kill names its limits.** A KILLED or REJECTED entry on performance grounds has a
  `**Not measured:**` line and says what limited the version that was tested (see the `kill-test`
  skill).
- **Refs point at what survives** (git hashes, branches, code, Lean modules), never at docs
  that are about to be deleted.
- **A named branch is on `origin` and runs** (D-153). Before naming one: commit the prototype, check
  that it builds and that an example, test or script on it runs, list the tests it is known to
  fail, and push it (ask first if the user has not approved the push). Write the branch with its
  commit. Never delete or force-push a named branch.
