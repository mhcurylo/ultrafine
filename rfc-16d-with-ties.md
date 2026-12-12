# RFC 16d: `with_ties` — return the whole tie class at the `k`-th score

Status: **draft for review (2026-12-12).** It builds on 16c (`rfc-16c-id-tiebreak.md`): 16c
makes the choice inside a tie deterministic, and 16d lets the caller ask for no choice at all.

## 0. Opinion and summary

**Recommendation: yes. Build it as an opt-in `with_ties: bool = False`, together with a
zero-cost, always-on tie counter in the certificate.** Three reasons:

1. **It is the only completely history-free answer.** With 16c, "the top `k`" is a function of
   the logical map, but at a tie it still picks by an id order that means nothing to the
   caller. `with_ties` removes the arbitrary choice: the result is
   `{ d : key(d) ≥ key_k }`, defined by scores alone (SQL `FETCH FIRST k ROWS WITH TIES`).
2. **It fits RAG.** A tie at the cut means the index cannot rank those chunks apart. For an LLM
   context it is better to see all of them, or to learn that the cut was contested, than to have
   one silently dropped. In practice exact-key ties are mostly duplicate or boilerplate chunks,
   which is why the counter matters as much as the opt-in.
3. **It is nearly free in the engine.** Pass 1 already keeps every tied candidate (16c §0.1),
   and in the cases that matter Pass 2 already reads them exactly. The cost the user expects is
   real, but it sits downstream:
   - more hits;
   - more payload reads (`read_value` per hit);
   - in the worst case an unbounded result, for example 10k identical chunks.

   That is what the cap in §3 handles.

**Also always on (no opt-in): `cert.ties_beyond_k: usize`.** It is the number of candidates
tied with the `k`-th key that were *not* returned. It costs nothing (see §2), and it tells a RAG
caller when to retry with `with_ties=True` or `dedup_by_doc_id=True`.

## 1. Contract

- **`with_ties = false` (default):** unchanged, `k` hits under `(key desc, id asc)` (16c).
- **`with_ties = true`:** let `key_k` be the `k`-th largest exact key among the candidates
  (after filter, TTL, `allowed_*`, `score_threshold` and `dedup_by_doc_id`). The result is every
  candidate with `key ≥ key_k`, ordered by `(key desc, id asc)`.
  - The result length is `≥ k`, or less than `k` if fewer candidates exist.
  - "Tie" means equal **exact integer key**: the cosine `i64` dot, the Dot / L2 `i128` key, the
    sparse `u64` dot. Two hits may show the same rounded `f32` score without being tied; that is
    not a tie.
  - Near ties (within ε) are out of scope. They are a ranking policy, not an exactness property.
- **`ordered = false` with `with_ties`:** the returned **set** is exact, as in 16c; the order
  and the sure winners' scores stay unspecified.
- **Batches:** `search_batch` applies the rule per query.
- **`search_sparse`:** the same rule over the `u64` scores (only scores `> 0`, as today).
- **Rejected combinations:**
  - `search_mmr`: MMR is a re-ranking with its own `k` and no score cut;
  - `rrf_fuse`: has its own `limit`. Fusion inputs can each be fetched `with_ties`, but the
    fused list keeps its exact-fraction order and its `limit`.

## 2. Why the engine needs no new pass

**Pass 1.** The proved soundness theorems already give:
- A **pruned** doc has `k ≤ countTrueGt key` (`*_pruned_sound`): at least `k` keys are strictly
  above it, so `key < key_k`. **No member of the tie class is ever pruned.**
- A **sure winner** `i` has `countTrueGe key_i ≤ k` (`*_winners_sound`). If `key_i = key_k`, the
  whole tie class fits inside the top `k`: nothing is tied beyond `k`.

So `W_sure ∪ B ⊇ { d : key(d) ≥ key_k }`. A candidate tied *beyond* `k` exists only if the
`k`-th key is not held by a sure winner. In that case `key_k` and every tied doc are in `B`,
which Pass 2 already reads exactly. The lemma is `tie_class_complete`, a corollary in the same
file as 16c's `tie_class_survives`.

**Pass 2 change.** Replace the boundary cut `take(need)` with
"`take(need)`, then keep taking while `key == key of the need-th`". The same pass yields
`ties_beyond_k`: it is the extra count, computed whether `with_ties` is on or off.

**Sparse.** Window stopping is strict (`bound < kth`, `window_prune_sound`), so every window
that could hold a key equal to `kth` is scored. The bounded heap gains a side list:
- A candidate with `score == root score` arriving when the heap is full goes to `tied`, instead
  of being dropped (with ties) or counted (without).
- When the root is evicted and `kth` rises, `tied` entries below the new `kth` are discarded.

The cost is one comparison per equal-score push. The heap stays size `k`, so the hot path is
unchanged.

**Store layer.** The over-fetch loop for `score_threshold` / `dedup_by_doc_id` asks the engine
for `m` hits *with ties*. The fetched set is then key-closed (`key ≥ key_m`), so after dedup and
threshold the final cut `key_k ≥ key_m` is always answerable from what was fetched. The
existing "top-`m` ⊂ top-`2m`" argument carries over unchanged.

## 3. The cap (the real cost)

An unbounded tie class is a footgun for LLM context budgets: a corpus of 10k identical
disclaimers, queried near them, would return 10k hits. Proposal:

- **`max_ties: Optional[int] = None`.** At most this many hits beyond `k`.
  - When the cap bites, the extras are cut by `id asc` (deterministic by 16c).
  - `cert.ties_beyond_k` still reports the full count, so the caller knows the class was cut.
- **Default when `with_ties=True` and `max_ties` is unset: `k`**, so at most `2k` hits.
  - `max_ties=-1`, or a separate `max_ties_unbounded` (bikeshed), means no cap, for audit and
    evaluation use.
  - **Open question for review:** is the default `k` or unbounded? I recommend `k`, because the
    safe default for the RAG use case matters more than purity, and the counter makes the
    truncation visible.

Engine cost is unchanged by the cap: ties are already read exactly. The cap only bounds
payload reads and result size.

## 4. API

**Rust:**
- `SearchOptions { with_ties: bool, max_ties: Option<usize>, .. }`;
- `SearchCertificate { ties_beyond_k: usize, .. }`.

**Python:**
- `search(..., with_ties=False, max_ties=None)`, likewise on `search_batch` and
  `search_sparse`;
- `cert.ties_beyond_k`;
- the `.pyi` stubs updated.

**Integrations** (LangChain, LlamaIndex, mem0): no change in v1. They pass `k` and expect `k`.
A later opt-in can forward the kwargs.

The certificate field also lands on `VerifiedIndex` results (with slot order at that layer).

## 5. Lean

- **`tie_class_complete`** (zero axioms), in the dense and the `FloorOf` metric forms:
  - every index with true key `≥ key_k` is in `sureWinners ∪ boundary`;
  - if a sure winner has key `key_k`, then `countTrueGe key_k ≤ k`.

  It is two applications of the existing `*_sound` theorems.
- **Sparse:** `window_complete`. A window whose bound is `≥ kth` is never skipped. This is the
  contrapositive of the strict stop rule, stated once.
- Both are registered in `AxiomCheck.lean`, and the gate is bumped.

## 6. Tests

- **Brute-force oracles:** `{ d : key ≥ key_k }`, ordered `(key desc, id asc)`, against
  `search` / `search_batch` / `search_sparse`. Cover:
  - cosine / Dot / L2;
  - filtered and unfiltered, ordered and set, serial and parallel;
  - tie classes before, straddling and after `k`;
  - tie classes larger than the cap;
  - `k ≥ n`.
- **`ties_beyond_k`** equals the oracle count with `with_ties` both on and off. It is 0 when
  there is no straddle, including when the whole tie class is in `W_sure`.
- **Interactions:**
  - `score_threshold` cutting through a tie class: impossible, a class passes or fails as a
    whole, and a test pins it;
  - `dedup_by_doc_id` with tied duplicates;
  - the over-fetch loop with ties at the fetch edge;
  - `search_mmr` and `rrf_fuse` reject or ignore the option, as specified.
- **Mutation kills:** off-by-one in the extended cut, `>=` vs `>` in the sparse side list, and
  the cap applied before the id order.
- **Perf:** `bench_pass_split` / `bench_batch`. Measure `with_ties=False` against the parent
  commit (expect no change), and `with_ties=True` on a duplicate-heavy corpus (records only the
  payload-read cost).

## 7. Order

After 16c lands: 16d reuses 16c's `TieOrder` and its Pass-2 cut. Estimate: a small engine
diff in the boundary cut and the sparse side list, a larger store / Python / docs diff, and
two Lean corollaries.
