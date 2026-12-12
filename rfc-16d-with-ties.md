# RFC 16d: `with_ties` — return the whole tie class at the `k`-th score

Status: **implemented 2026-12-12** (steps 1–4 of §7). Notes against the design:
- The policy rides on the engine's `TieOrder` value (`fn policy()`, default `Cut`), so no
  engine signature grew a parameter; `BySlot` stays `Cut`, the store's `ById` carries it.
- Store over-fetch (§3) is simpler than written: with dedup / threshold the engine fetch is
  `IncludeAll`, i.e. key-closed. Every record with key `≥ key_m` is then fetched, so the
  post-dedup / post-threshold ranking is exact down to `key_m` *including* the `key_m` class,
  and the extra "refetch when `key_k == key_m`" case cannot arise. Only the existing
  "fewer than `k`" doubling remains. Killing the key-closed fetch is a tested mutant.
- Python `search_mmr` has no `with_ties` kwarg (a `TypeError`); Rust `search_mmr` returns
  `InvalidParameter`.
- Lean: `tie_class_complete`, `winner_class_fits` and their `metric_` forms, plus
  `window_complete`; gate 199 → 204.
- Tests: `tests/component_with_ties.rs` (parse table, dense oracle over 3 metrics × filters ×
  serial / parallel × batch, dedup and threshold oracles, sparse oracle) and the review's heap
  cases in `sparse.rs`. 8 / 8 mutants killed (§6 list plus the store cut and fetch).

Original status: approved with revisions (review 2026-12-12), ready to implement. It builds on 16c
(`rfc-16c-id-tiebreak.md`, implemented): 16c makes the choice inside a tie deterministic, and
16d lets the caller ask for no choice at all. Section 0 records the review and what was checked;
sections 1–7 are the revised design.

## 0. Review outcome

**Accepted:**
1. **Drop `ordered` everywhere** (store, raw index, Python, integrations, `rig-ultrafine`; §4).
   No external interface carries it. Every store search returns exact scores ordered by
   `(exact key desc, id asc)`.
   - *Checked before accepting*, on arxiv 100k × 768d, warm, release build: set mode vs ordered
     is **0.995× / 0.999×** (k = 10, 1T / 5T) and **0.996× / 0.993×** (k = 100). So it is
     noise. The `W_sure` exact reads it skips are ~k INT16 dots (sub-µs) in a ≈1 ms query.
   - That removes the set-mode carve-outs from 16c (unspecified order, estimated scores) and
     halves every test matrix.
   - A cold-disk, zero-read mode would come back as a separately typed `search_ids(...)`, and
     only if measured.
2. **Tie control is `with_ties` + `max_results`.** `max_results` is a **total** cap, which
   answers a context budget more directly than counting extras. There is no `max_ties`, no
   `-1` sentinel and no unbounded flag.
3. **`with_ties=True` with no `max_results` means unbounded** (SQL `WITH TIES`,
   `rrf_fuse(limit=None)`). This replaces my "default cap `k`". Callers that want a RAG safety
   cap pass `max_results`, and `ties_beyond_k` makes any truncation visible.
4. **Parse at the boundary** into `TiePolicy` (§2). Invalid combinations are rejected and never
   defaulted.
5. **Sparse heap fix.** My §2 said "when the root is evicted, `kth` rises". That is wrong: an
   eviction can keep `kth` equal, for example `(10, "a")` evicting `(10, "d")`. The exact
   invariant is in §3.
6. **Dedup / threshold:** `ties_beyond_k` counts distinct post-dedup, post-threshold records.
   Under `dedup_by_doc_id` it can cost an extra fetch, so it is not strictly zero-cost there
   (§3).
7. **Wording:** `StoreSearchHit.score` is `f64`, not `f32` (checked: `store.rs`).

**Sequencing:** the review asked for 16c, 17.4 and RFC 14 first. All three are on main:
- 16c: `ae54dbd`;
- 17.4: `be3201f`;
- 14: `64b34fb`.

So 16d is unblocked.

## 1. Why build it

- **It is completely history-free.** The result is `{ d : key(d) ≥ key_k }`, defined by scores
  alone: no id order, no choice.
- **It fits RAG.** A tie at the cut means the index cannot rank those chunks apart. An LLM
  context should see all of them, or at least learn that the cut was contested.
  - Exact-key ties are mostly duplicate or boilerplate chunks, so the always-on counter matters
    as much as the opt-in.
- **The engine cost is nil.** Pass 1 already keeps every straddling tied candidate (16c,
  `tie_class_survives`), and Pass 2 already reads them exactly. The cost is downstream:
  - more hits;
  - more payload reads;
  - an unbounded result when the caller asked for one.

## 2. Contract and API

**Python:**

```python
search(q, k=10, ..., with_ties=False, max_results=None)        # same on search_batch
search_sparse(q, k=10, ..., with_ties=False, max_results=None)
```

There is no `ordered` parameter anywhere (§4).

**Rust:**
- `SearchOptions { with_ties: bool, max_results: Option<usize>, .. }`, with `ordered`
  removed;
- `SearchCertificate { ties_beyond_k: usize, .. }`.

**Boundary parse.** It happens once, in `SearchOptions::tie_policy()`, which is called by every
store search before any work:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TiePolicy {
    #[default]
    Cut,                // exact top-k under (key desc, id asc)
    IncludeAll,         // the whole k-th tie class, unbounded
    IncludeUpTo(usize), // invariant: m > k
}
```

| `with_ties` | `max_results` | result |
|---|---|---|
| false | None | `Cut` |
| false | Some(_) | **`InvalidParameter`** (a cap without ties is just `k`) |
| true | None | `IncludeAll` |
| true | Some(m), m > k | `IncludeUpTo(m)` |
| true | Some(m), m ≤ k | **`InvalidParameter`** (cannot include any tie) |

`k = 0` returns no hits and `ties_beyond_k = 0`, under any policy that parses.

**Semantics.** Let `key_k` be the `k`-th largest exact key among the candidates, after filter,
TTL, `allowed_*`, `score_threshold` and `dedup_by_doc_id`.
- **`Cut`:** the first `k` under `(key desc, id asc)`.
- **`IncludeAll`:** every candidate with `key ≥ key_k`, in the same order.
- **`IncludeUpTo(m)`:** that list cut to `m`. The tie class is cut by `id asc`.
- **`ties_beyond_k`:** the number of candidates with `key = key_k` that were **not** returned.
  - It is 0 when fewer than `k` candidates exist (no `k`-th key).
  - It is 0 under `IncludeAll`.
  - It is the full unreturned count under `Cut` and `IncludeUpTo`.
- **"Tie"** means an equal exact integer key: the cosine `i64` dot, the Dot / L2 `i128` key, the
  sparse `u64` dot. Two hits can show the same `f64` `score` without being tied (rounding);
  that is not a tie. Near ties (within ε) are a ranking policy and are out of scope.
- **`score_threshold`** cannot cut through a tie class: a class passes or fails as a whole.
- **Not available:**
  - `search_mmr`: MMR re-ranks with its own `k` and has no score cut. It keeps the 16c order
    and rejects `with_ties`.
  - `rrf_fuse`: it has its own `limit`. Inputs may each be fetched `with_ties`.

## 3. Implementation

**Dense Pass 2** (`finish_search`, engine). With `ordered` gone, Pass 2 always reads the sure
winners exactly and sorts. The boundary cut `take(need)` becomes:
- take `need`;
- then, if the policy includes ties, keep taking while `key == key of the need-th`, up to the
  cap;
- then count the rest of the run that has that key: that is `ties_beyond_k`.

All of these candidates are already exactly scored in `boundary_scored`, so this adds no reads.
When the `k`-th key is held by a sure winner, the class is complete inside the top `k`
(`countTrueGe key_k ≤ k`), so there is nothing beyond it and `ties_beyond_k = 0`. Lean
`tie_class_complete` (§5) states this.

**Sparse heap** (`search_by`, review fix). The heap holds the top `k` by
`(score, Reverse(id))`; `kth` is the root's score. A side store `tied` holds candidates with
`score = kth` that are not in the heap. Under `Cut` a counter is enough; under the include
policies it is a list. The rules for a full heap:
- **The incoming candidate loses to the root:**
  - if `score == kth`, push it to `tied`;
  - otherwise drop it.
- **The incoming candidate beats the root and evicts `old_root`:**
  - if the new root's score is greater than `old_kth`, clear `tied` and drop `old_root`;
  - if it equals `old_kth`, push `old_root` to `tied`.

At the end, `tied` holds exactly the candidates with `score = kth` outside the heap. They go
through the final `(score desc, id asc)` sort and then the policy cut. Window stopping stays
strict (`bound < kth`), so every window that could hold a `kth` score is scored
(`window_prune_sound`).

**Store over-fetch** (`score_threshold` / `dedup_by_doc_id`).
- Fetch `m` candidates with an include-ties fetch from the engine, which makes the fetched set
  key-closed: it holds every candidate with key `≥ key_m`.
- After dedup and threshold, the final `key_k ≥ key_m`.
  - If `key_k > key_m`, the whole `key_k` class is already inside the fetch.
  - Only when `key_k == key_m` can the class (after dedup) extend past the fetch. Then double
    `m` and retry, as the loop already does for "fewer than k".
- With `with_ties=false` the same check is still needed to compute `ties_beyond_k` exactly
  under dedup. On a huge duplicate cluster that is real work, not free; without dedup or
  threshold it is free (the engine count).

**Batches:** the same policy applies per query. Each `search_batch` result equals the single
search of that query (the existing parity tests, extended).

## 4. Removing `ordered` everywhere

The user asked for a full removal if possible (2026-12-12). It is possible, because **no
external interface carries `ordered`**:

| Integration | Its contract | Our use |
|---|---|---|
| LangChain `VectorStore` / `BaseRetriever` | no `ordered` | hard-coded `True`; `UltrafineRetriever.ordered` is our own field |
| LlamaIndex `VectorStoreQuery` | no `ordered` | `as_llamaindex_retriever(ordered=…)` is our own helper |
| mem0 `search(query, vectors, limit, filters)` | no `ordered` | not used |
| rig `VectorSearchRequest` | no `ordered` | `rig-ultrafine` sets `ordered: true` in our `SearchOptions` |

So `ordered` is removed from every API we own:
- **Rust:**
  - `SearchOptions.ordered`;
  - `VerifiedIndex::search_*` / `search_batch_*` / `search_filtered_*` / `search_f32_timed`
    parameters;
  - the engine's set-mode branch in `finish_search`: sure winners are always read exactly,
    and the zero-read `W_sure` path goes.
  - `certified_zero_read` keeps its meaning: an empty boundary (`B`). The certificate is
    unchanged otherwise.
- **Python:**
  - `VerifiedStore.search` / `search_batch`;
  - `VerifiedIndex.search*`;
  - `rag.py` `retrieve(...)`, `as_langchain_retriever` and `as_llamaindex_retriever`;
  - `UltrafineRetriever.ordered`;
  - the `.pyi` stubs.
- **`rig-ultrafine`:** the `ordered: true` line.
- **Benches, tests, docs:**
  - the `ordered=` arguments are dropped;
  - set-mode test legs collapse into the ordered ones;
  - README / PYTHON_LIBRARY / FEATURES lose the "zero-read `W_sure`" mode;
  - the 16c set-mode paragraph becomes historical.
- **Golden:** the cross-arch transcript drops its unordered entries. **Its hashes change
  deliberately**, and that change is reviewed in the transcript diff (no format compat).
- **Cost:** none measurable warm (store: 0.993–0.999×, §0). A cold mmap index pays about `k`
  extra exact-row reads per query. If that ever matters, a typed `search_ids(...)` comes back
  behind a measurement, not as a flag.

## 5. Lean

- **`tie_class_complete`** (zero axioms), in the dense and the `FloorOf` metric forms, as
  corollaries next to `tie_class_survives` in `TieClass.lean`:
  - every index with true key `≥ key_k` is in `sureWinners ∪ boundary`;
  - a sure winner with key `key_k` implies `countTrueGe key_k ≤ k`.
- **`window_complete`** (sparse): a window whose bound is `≥ kth` is never skipped. This is the
  contrapositive of the strict stop rule.
- The sparse heap invariant above is checked by tests against a brute-force oracle, not proved.
  It is bookkeeping, not pruning.
- The new theorems are registered in `AxiomCheck.lean`, and the gate is bumped.

## 6. Tests

- **Policy parse:** every row of the table, including `m == k` and `m < k` (rejected),
  `max_results` without ties (rejected) and `k = 0`. Covered in both the Rust and Python APIs.
- **Brute-force oracles:** `{ d : key ≥ key_k }` ordered `(key desc, id asc)`, with the policy
  cut and `ties_beyond_k`, against `search` / `search_batch` / `search_sparse`. Cover:
  - cosine / Dot / L2;
  - filtered and unfiltered, serial and parallel;
  - tie classes before, straddling and after `k`;
  - classes larger than `m`;
  - `k ≥ n`;
  - the whole class inside `W_sure` (`ties_beyond_k = 0`).
- **Sparse heap:** the review's cases as unit tests:
  - `(10, "a")` evicting `(10, "d")`;
  - `(20, "x")` evicting `(10, "c")` while `(10, "a")` stays root;
  - a randomized oracle over many equal scores.
- **Interactions:**
  - `score_threshold` at a tie class;
  - `dedup_by_doc_id` with tied duplicates and with a tied class spanning the fetch edge
    (`key_k == key_m`);
  - `search_mmr` rejects `with_ties`.
- **Mutation kills:**
  - off-by-one in the extended cut;
  - `>` vs `≥` in the sparse `kth` comparison;
  - not moving `old_root` to `tied` on an equal-key eviction;
  - applying the cap before the id order.
- **Perf:** `bench_batch.py --store`, parent vs new. Expect no change with `with_ties=False`
  (the store now always reads the ≤ k sure winners, measured as noise above). Also record the
  payload-read cost of `with_ties=True` on a duplicate-heavy corpus.

## 7. Order of work

1. Remove `ordered` everywhere (§4), update the golden, then commit.
2. Add `TiePolicy`, the parse, `ties_beyond_k`, the dense cut and the over-fetch.
3. Add the sparse heap with `tied`.
4. Add Lean `tie_class_complete` / `window_complete`, then docs (README, `.pyi`, 16b
   paragraph).
