# RFC 16c: history-independent tie-breaking (`id asc`)

Status: **implemented 2026-12-12.** As designed (§1–§3), with these notes:
- **Historical (16d):** `ordered` and the unordered (`set`) mode were later removed everywhere
  (`rfc-16d-with-ties.md` §4). Every search is now ranked with exact scores, so the set-mode
  text below (§1.4, §2 `ordered = false`, §5) describes the pre-16d API only.
- `TieOrder::tie_cmp` (`BySlot` in the engine, `ById` in the store) threads through every
  store-facing engine entry point, `search_mmr` included. The public `VerifiedIndex` API is
  unchanged.
- Sparse uses `SparseIndex::search_by(.., tie_key)`. The heap skips on the score before building
  the key, so ids are touched only on an equal or higher score.
- Lean `TieClass.lean` (zero axioms): `tie_class_survives`, `metric_tie_class_survives` and
  `mem_or_not`. `SparseGuardrail.RanksBefore` now takes any strict order on tie keys. The gate
  went from 196 to 199.
- Tests: `tests/component_tie_order.rs` (6 tests: all metrics, single / batch, filtered,
  ordered / set, serial / parallel, sparse, the cosine quantization collision, re-upsert /
  compact / checkpoint / WAL replay, dedup / threshold / MMR). Three mutants are killed:
  - store tie order back to slot (5 tests fail);
  - sparse key back to slot;
  - sparse early skip `<` → `<=`.

  Two oracles that ranked ties by slot were moved to id order: the `component_sparse` brute
  force and `prop_store_metrics_exact_vs_bruteforce`.
- The cross-arch golden hashes are **unchanged**: in that corpus the ids (`d00000`…) are already
  in slot order.
- Perf: `bench_batch.py arxiv768_100k --store --filter 1 0.1`, release, parent vs new, M5 5T
  cap. Every cell is within noise (±3 %, both signs). For example, unfiltered 5T single was
  1078.6 vs 1125.0 QPS and Q=100 3771 vs 3766.

## 0. Review against the code

The draft's core claim holds: the tie-break has to move into Pass 2, Pass 1 needs no change,
and the cost stays off the hot path. Corrections and additions:

1. **Pass 1 never decides a `#k / #(k+1)` tie. This already follows from proved theorems**, so
   it needs no new reasoning, only a named corollary:
   - `metric_winners_sound` / `certifyTopK_winners_sound`: a sure winner `i` has
     `countTrueGe K_i ≤ k`. A tie class that straddles `#k / #(k+1)` has at least `k + 1` keys
     `≥ s`, so none of its members is a sure winner.
   - `metric_pruned_sound` / `certifyTopK_pruned_sound`: a pruned `j` has
     `k ≤ countTrueGt K_j`, so `K_j` is strictly below the `k`-th key, and `j` is not in that
     tie class.

   Both hold for whatever order the streaming scan visits docs in, and for the parallel
   partition merge, because those only produce intervals the theorems already cover.
   Stage 1.5 re-certifies with `certify_topk_scores`, which is covered as well.
2. **The draft's "zero Lean changes" is slightly off for sparse.** `SparseGuardrail.RanksBefore`
   is stated as `(score desc, slot asc)`. The proof of `window_prune_sound` uses only the
   strict score inequality, so the change is to generalize the tie key (any strict order on
   ids), not to re-prove anything.
3. **`state_hash()` is already history-independent**: it sorts its entries by id
   (`state_hash.rs`). This RFC changes search results only, and the 16a golden hash does not
   move.
4. **The guarantee in unordered (`set`) mode is narrower than "results".**
   - The **id set** is invariant, because boundary truncation is exact and uses `id asc`.
   - Sure winners report a *Stage-1 estimate* score in set mode.
   - Which docs end up in `W_sure` rather than `B` can depend on the slot layout: the streaming
     scan's running thresholds see docs in slot order, and the parallel split cuts by slot range.
   - So in set mode, the order and the reported scores are not part of the contract.
5. **Certificates are diagnostics, not part of the contract, in either mode.** That covers
   `sure_winners_count`, `boundary_rescore_count`, `exact_reads_performed`, `pruned_count`,
   `tau` and `sigma`, for the same reason as item 4. The invariance tests record whether they
   happen to match; they do not assert it.
6. **Other consumers of the order. Each one is either covered by the fix or explicitly out of
   scope:**
   - **`dedup_by_doc_id`** keeps the first hit per `doc_id`, so the representative becomes the
     best score, then the smallest `id`. Covered.
   - **The over-fetch loop** (`score_threshold` / dedup doubles `target_fetch`) relies on
     "top-`m` is a prefix of top-`2m`". That holds for any strict total order, and so for
     `(score desc, id asc)`. Covered.
   - **`search_mmr`** picks the first candidate on an equal f64 MMR value, in fetch order, so it
     inherits `id asc` from the fetch. It is float-based, so it stays outside the exact contract
     (as it is today), but its result is no longer history-dependent.
   - **`list` / `scroll` / `list_page`** paginate in slot order with an epoch-checked cursor.
     They are not searches and are out of scope; their docs will say "storage order".
   - **`VerifiedIndex` brute-force oracles** (`exact_brute_force_*`) keep `slot asc`. Slot is
     the identifier at that layer.
7. **Preconditions of "same logical map".** Both stores need:
   - the same metric, dimension and `sparse_scale` (the sparse scale is a persisted config
     value, not derived from data);
   - TTL evaluated at the same `now`.

   Dense codes are per-document (per-doc block scales, INT16 rows, Q20.20 norms), so equal
   records give equal keys whatever the history.

## 1. Contract

- **`VerifiedIndex` (engine):** `(exact key desc, slot asc)`, unchanged. Here the slot *is*
  the identifier.
- **`VerifiedStore`, for `search`, `search_batch` and `search_sparse`:**
  `(exact key desc, id asc)`.
  - `id` is the primary record id, compared with `str::cmp`. That is UTF-8 byte order, which
    equals Unicode code-point order and matches Python `str` comparison and `rrf_fuse`.
  - Never compare on `doc_id`: it is not unique and may be `None`.
  - The exact key is:
    - cosine: the `i64` dot of the unit codes;
    - Dot / L2: the `i128` metric key;
    - sparse: the `u64` dot.
- **`ordered = true`:** the full result is a function of the logical map and the query alone:
  ids, order, `score` bits and `raw_score` bits. That includes ties inside `W_sure` and ties
  across `#k / #(k+1)`.
- **`ordered = false`:** the **set of ids** is a function of the logical map and the query
  alone. The order and the scores of sure winners are unspecified (as today).
- **Quantization collisions:** two distinct `f32` inputs that land on the same integer key at
  `#k / #(k+1)` are now resolved by `id asc`, not by whichever record was written first. The
  erased sub-quantization difference is not recovered; that is a boundary property (16b).

## 2. Why Pass 1 and the proofs stay as they are

You cannot fix this by re-sorting the `k` results after the engine returns. By then a
`#k / #(k+1)` tie broken by `slot asc` has already dropped the `#(k+1)` candidate. The
tie-break has to sit where Pass 2 truncates `B`.

- **Dense Pass 1** (`StreamingTopK`, `certify_topk_scores`, `partition_with_thresholds`):
  - prune only on `hi < tau` (and `ub < cutoff·2^s` for Dot / L2, the floor form proved by
    `lazy_prune_floor_iff`);
  - certify only on `lo > sigma`.

  By §0.1, every member of a straddling tie class reaches Pass 2 as a boundary doc and is read
  exactly.
- **Sparse:** window stopping is `bound < kth`, which is strict. A window bounded *at* `kth` is
  scored, so a doc with `score = kth` and a smaller id cannot be skipped
  (`window_prune_sound`).
- **Lean work:**
  - (a) `tie_class_survives`: a corollary of the two `*_sound` theorems, stated in both the
    dense and the metric (`FloorOf`) forms. If doc `i` has key `s`, at least `k + 1` keys are
    `≥ s` (`k + 1 ≤ countTrueGe s`) and fewer than `k` keys are `> s`
    (`countTrueGt s < k`), then `i` is neither a sure winner nor pruned, so it is in `B`.
  - (b) generalize `SparseGuardrail.RanksBefore` from a slot to an abstract tie key with a
    strict order.

  Both stay zero-axiom, are registered in `AxiomCheck.lean`, and bump the xtask gate (196 → new
  count).

## 3. Implementation

1. **The tie order is a monomorphized parameter, not a closure stored at runtime:**

   ```rust
   pub(crate) trait TieOrder: Sync {
       fn cmp(&self, a: usize, b: usize) -> Ordering; // called only on equal keys
   }
   pub(crate) struct BySlot;                                // VerifiedIndex
   pub(crate) struct ById<'a>(pub &'a [Option<String>]);    // VerifiedStore (slot_to_id)
   ```

   `ById` compares `slot_to_id[a].as_deref()` with `slot_to_id[b].as_deref()`. Candidates are
   live slots, so neither side is `None`.
2. **Dense:** `finish_search` (the single Pass-2 site, shared by the single-query and batch
   paths) takes `tie: &T`. `by_key` becomes
   `b.2.cmp(&a.2).then_with(|| tie.cmp(a.0, b.0))`, which governs both:
   - `boundary_scored` sorting and `take(need)` (the `#k / #(k+1)` cut);
   - the final `final_pairs` sort, including equal keys inside `W_sure` in ordered mode.

   The parameter threads through:
   - `search_padded_i16_unchecked`;
   - `search_padded_mapped`;
   - the batch entry point the store uses.

   The public `VerifiedIndex` API keeps its signatures and passes `BySlot`. Pass 1, the SIMD
   kernels and the read order (ascending slot, for monotone I/O) are untouched.
3. **Sparse:** `SparseIndex::search` gets a tie-key function `key: impl Fn(usize) -> K` with
   `K: Ord`.
   - The heap element becomes `Reverse<(u64, Reverse<K>, usize)>`. The root is then the lowest
     score and, among equal scores, the largest key, so it is evicted by a smaller key.
   - The final sort is `(Reverse(score), key)`.
   - Raw `SparseIndex` callers pass `|s| s`; the store passes `|s| slot_to_id[s].as_deref()`.
4. **Rejected alternative: a precomputed `id_rank: Vec<u32>` per slot.** It would make
   comparisons free, but every insert would shift O(n) ranks. String comparisons happen only on
   exact key ties in Pass 2 (at most `|B| + k` elements) and on equal-score heap pushes, so they
   are not worth avoiding.
5. **Docs:**
   - The README "tie-breaks by slot" line becomes "by record id".
   - `search_sparse`'s doc comment becomes `(score desc, id asc)`.
   - `list` / `scroll` are documented as storage order.

## 4. Tests

New file `tests/component_tie_order.rs`, covering cosine, Dot and L2 (single and
`search_batch`, filtered and unfiltered, ordered and set, serial and parallel) and
`search_sparse`.

1. **Boundary ties:**
   - identical vectors at `#k / #(k+1)`;
   - a three-way tie straddling `k`;
   - two distinct `f32` vectors that quantize to the same key.

   The smallest ids win. Mixed-case (`"B"` < `"a"`) and non-ASCII ids are compared in byte
   order.
2. **Insert-order permutations:** the same records inserted ascending, descending and shuffled.
   Assert:
   - equal `state_hash()`;
   - ordered mode: ids plus `score` / `raw_score` bits are identical;
   - set mode: the id sets are equal.
3. **Churn:** re-upsert the tied winner `"a"` (payload change only), so its slot moves past
   `"b"`. `"a"` still wins:
   - right after the upsert;
   - after `compact()`;
   - after checkpoint + reopen;
   - after WAL replay (crash without checkpoint).
4. **Consumers:**
   - `dedup_by_doc_id` picks the smallest id among the tied best of a `doc_id`;
   - a `score_threshold` over-fetch with ties at the fetch edge;
   - `search_mmr` over tied candidates is permutation-invariant.
5. **Mutation kills:** reverting `by_key` or the sparse heap key to slot order must fail
   tests 1–3.
6. **Cross-arch golden** (`component_cross_arch.rs`, store-level): first check whether its
   transcript has exact-key ties whose order changes from slot to id. If it does, inspect the
   transcript diff, then update the golden hashes in the same commit (no format compat needed).
   CI confirms on x86 and ARM.
7. **Performance:** `bench_pass_split` and `bench_batch` (1M and 100k, 1T and 5T) A/B against
   the parent commit. Accept no Pass-1 change, and Pass 2 within noise.

## 5. Docs (16b paragraph)

> Across dense search, sparse search and `rrf_fuse`, exact integer score ties are broken by
> record `id` in UTF-8 byte order (`id asc`), never by internal storage slot. With `state_hash()`
> this makes stored state and ordered search results invariant to insertion order, updates,
> WAL replay and compaction; unordered search guarantees the same id set.

## 6. Out of scope

- `list` / `scroll` order.
- Certificate counts.
- Making set-mode scores exact (that is what `ordered = true` is for).
- `doc_id`-level ordering beyond dedup.
