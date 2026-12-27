import Ultrafine.Guard.Dot
import Ultrafine.Guard.TopK
import Ultrafine.Guard.Rrf
import Ultrafine.Wal.Model
import Ultrafine.Wal.Calls
import Ultrafine.Wal.Delta
import Ultrafine.Guard.MetricCheck
import Ultrafine.Guard.Streaming
import Ultrafine.Guard.Wrap
import Ultrafine.Guard.Layers
import Ultrafine.Guard.SearchCheck

open Ultrafine

/-!
Thin native CLI shell (`ultrafine-guard`) over the zero-axiom Lean 4 verified kernel
(`trackedDotScaled`, `sumTracked`, `trackedDotExactInput`, `uniformizeErr`, `certifyTop1`).

Modes:
  --self-test
      Runs deterministic boundary assertions + dot-product consistency checks.
      Exits 0 on success, 1 on failure.

  --mode scores [--uniform]
      Reads TSV lines on stdin:
        <qid>\t<v0>:<e0> <v1>:<e1> ...
      Calls `certifyTop1` (or `certifyTop1 (uniformizeErr scores)` with `--uniform`)
      and emits one TSV line per query:
        <qid>\tSAFE|AMBIG|EMPTY\t<topIdx>\t<topVal>\t<topErr>\t<prunedCount>\t<totalCount>\t<fallbackIndicesCSV>
      Semantics:
        - SAFE:  topIdx is provably strict argmax; prunedCount = totalCount - 1; fallbackIndicesCSV is empty.
        - AMBIG: fallback set is `topIdx :: overlapping`; prunedCount = totalCount - fallbackCount;
                 fallbackIndicesCSV lists `topIdx,ov0,ov1,...`.
        - EMPTY: empty score list; topIdx = -1, counts = 0, fallbackIndicesCSV is empty.

  --mode topk --k K [--uniform]
      Reads the lines of `--mode scores`, calls `certifyTopK K` (over `uniformizeErr scores` with
      `--uniform`) and emits one TSV line per query:
        <qid>\t<SAFE|AMBIG>\t<tau>\t<sigma>\t<prunedCount>\t<totalCount>\t<sureWinnersCSV>\t<boundaryCSV>
      SAFE: the boundary is empty.

  --mode dot-blockwise [--uniform] [--emit-scores]
      Streams corpus definitions then queries on stdin:
        D\t<docIdx>\t<b0_scale>:<b0_err>:<c0,c1,...>;<b1_scale>:<b1_err>:<...>
        Q\t<qid>\t<q0,q1,...>
      Evaluates every block directly with `trackedDotScaled`, combines via `sumTracked`,
      and runs `certifyTop1`. With `--emit-scores`, writes `S\t<qid>\t<v0>:<e0> ...`
      before each verdict line for bit-for-bit differential audits.

  --mode wal-replay
      Replays a WAL script from stdin through `applyOp` (`Wal/Model.lean`) / `compact`:
        U\t<id>\t<vecTag>\t<plTag>   upsert
        D\t<id>                      delete
        P\t<id>\t<plTag>             update payload (no-op on missing id)
        X                           clear
        C                           checkpoint (observationally identity, `checkpoint_sound`)
        K                           compact
      Emits the surviving live entries in slot order: `L\t<id>\t<vecTag>\t<plTag>`.

  --mode metric
      Checks engine per-document metric steps (`Guard/MetricCheck.lean`, `StepOk`):
        <id>\t<kind>\t<params>\t<shift>\t<v>\t<e>\t<cut>\t<cq>\t<rq2>\t<skip>
      kind/params: `D` `N` | `L` `a,N,U` | `H` `W,C,S`; `cut` is an Int or `-` (empty-heap
      sentinel); `cq`, `rq2`, `skip` (0/1) are the engine's outputs. Emits `<id>\tOK`, or
      `<id>\tFAIL\t<floor>\t<radius>\t<skip>` with each check as 1 (passed) or 0.

  --mode block
      Checks the test that drops a tile on the bounds of its block (`BlockOk`):
        <id>\t<kind>\t<shift>\t<lo>\t<hi>\t<m>\t<d>\t<cut>\t<skip>\t<N0>:<U0> <N1>:<U1> ...
      kind: `D` | `L,a`; the documents `N:U` are those of the block; `lo`, `hi` and `m` (bounds on
      `N` and on `N·U·N`) and `skip` are the engine's outputs. Emits `<id>\tOK`, or
      `<id>\tFAIL\t<bounds>\t<skip>` with each check as 1 (passed) or 0.

  --mode hybrid-block
      Checks the test that drops a hybrid tile on its maximum sparse score (`HybridBlockOk`):
        <id>\t<W>\t<C>\t<shift>\t<sMax>\t<d>\t<cut>\t<skip>\t<S0> <S1> ...
      Emits `<id>\tOK`, or `<id>\tFAIL\t<bounds>\t<skip>` with each check as 1 (passed) or 0.

  --mode cosine-skip
      Checks the threshold of the cosine lazy skip against `lazyVThresh` (`Guard/Streaming.lean`):
        <id>\t<cut>\t<eMax>\t<threshold>
      Emits `<id>\tOK`, or `<id>\tFAIL\t<expected threshold>`.

  --mode wrap
      Checks a kernel score that may be accumulated modulo 2^32 (`Guard/Wrap.lean`, `WrapOk`):
        <id>\t<score>\t<block>;<block>;...      block: <qScale>:<zp>:<step>:<q0,q1,...>:<c0,c1,...>
      The exact score is the sum of `asymBlockDotShifted` over the blocks (`c` are shifted codes).
      Emits `<id>\t<verdict>\t<fits>`: `EXACT`, `WRAP` (an `i32` congruent to the exact score) or
      `FAIL`; `fits` is 1 when the exact score fits in `i32`, where `WRAP` cannot occur
      (`wrapOk_exact`).

  --mode search
      Runs a whole dense search (`Guard/SearchCheck.lean`, `searchRun`):
        <qid>\t<k>\t<limit>\t<shift>\t<id>:<key>:<v1>:<e1>:<v2>:<e2> ...
      One token per document: its id, its exact key, and its key intervals in the scan and in the
      refinement pass, which runs when the boundary holds more than `limit` documents. Checks
      `SearchOk`: both intervals contain `key / 2^shift` (floor), and the ids are distinct. Emits
        <qid>\tOK\t<refined>\t<tau>\t<sigma>\t<winners>\t<boundary>\t<top ids>\t<tie ids>
      or `<qid>\tFAIL\t<intervals>\t<ids>` with each check as 1 (passed) or 0. After `OK`, the ids
      are those of the brute-force ranking (`searchRun_exact`).

  --mode sparse-layers --k K
      Reads layers of scored slots (`Guard/Layers.lean`):
        L                     start a layer
        S\t<slot>\t<score>    a slot of the current layer and its score (slots distinct)
      Takes each layer's top K with its K-th tie class (`inTopTies`), then `topTies` over
      their union, and emits it in layer order: `H\t<slot>`. Exits 1 if it differs from
      `topTies` over all slots (`layout_layered_topTies_exact` proves it never does).

  --mode rrf
      Exact RRF fusion (`Guard/Rrf.lean`, `sumTerms`, `Frac.before`):
        <qid>\t<k>\t<limit>\t<w0>:<id0,id1,...>;<w1>:<id0,id1,...>;...
      Emits `<qid>\t<id0:num0:den0,id1:num1:den1,...>`.

  --mode ttl
      WAL + TTL script (`Wal/Model.lean`, `expiresAlive`, `lookupAt`, `purge`):
        U\t<id>\t<vec>\t<pl>\t<exp|->   upsert with optional expiry
        D\t<id>                         delete
        P\t<id>\t<pl>\t<exp|->          update payload with optional expiry
        X | K                           clear | compact
        G\t<now>                        purge expired at `now`, emit `P\t<now>\t<purged>`
        R\t<now>                        emit `V\t<now>\t<id:vec:pl ...>` of visible live entries

  --mode calls
      Crash-atomic multi-op calls (`Wal/Calls.lean`, `encodeCalls`, `recoverWhole`):
        C\t<op0>;<op1>;...              record one API call (ops: U:id:v:p | D:id | P:id:p | X)
        T\t<tag>\t<n>                   replay `recoverWhole ((encodeCalls calls).take n)` and
                                        emit `O\t<tag>\t<id:vec:pl ...>`

  --mode dot-l2
      Cauchy-Schwarz L2 bounds and Stage-1 / Stage-1.5 exactness (`Guard/Dot.lean`, `TopK.lean`):
        <id>\t<q>\t<qHat>\t<d>\t<dHat>\t<qB>\t<rB>\t<qResB>\t<dHatB>\t<v1>\t<e1>\t<v15>\t<e15>
      Emits `<id>\tOK`, or `<id>\tFAIL\t<len>\t<norms>\t<s1>\t<s15>`.

  --mode streaming
      Segmented `TrackedVal` streaming scan (`Guard/Streaming.lean`, `scanSegmented`,
      `scanSegmentedRev`, `certifyTopK`):
        <qid>\t<k>\t<seg0>|<seg1>|...   (segments are space-separated `<v>:<e>` pairs)
      Emits `<qid>\tOK\t<tau>\t<sigma>\t<winnersCSV>\t<boundaryCSV>` (sorted indices) or FAIL.

  --mode delta
      Main + Delta chunk overlay, merges, and folds (`Wal/Delta.lean`):
        M\t<op>                         apply op to Main (`U:id:v:p`, `D:id`, `P:id:p`, `X`)
        NEW                             start a new Delta chunk
        W\t<op>                         append op to current Delta chunk
        MERGE                           merge last two Delta chunks via `Delta.seq`
        FOLD\t<n>                       fold first `n` Delta chunks into Main
        Q\t<id0,id1,...>                assert Delta overlay equals full `replay`, emit
                                        `R\t<id=v:p ...>`

  --mode layers
      Layered 3-valued filter plans (`Plan3`, `layeredPlan3`) and 2-valued masks (`overlay`):
        P3\t<id>\t<nSlots>\t<mDef>:<mUnc>\t<t0>:<d0>:<u0>;<t1>:<d1>:<u1>;...
        P2\t<id>\t<nSlots>\t<mSet>\t<t0>:<l0>;<t1>:<l1>;...
      Emits `<id>\tOK\t<defCSV>\t<uncCSV>` (P3) or `<id>\tOK\t<outCSV>` (P2), or `<id>\tFAIL`.
-/

private structure QuantBlock where
  scale : Int
  err : Nat
  coords : List Int
  len : Nat

private structure QuantDoc where
  blocks : List QuantBlock

private def stripLineEnd (s : String) : String :=
  let s1 := if s.endsWith "\n" then s.dropEnd 1 |>.toString else s
  if s1.endsWith "\r" then s1.dropEnd 1 |>.toString else s1

private def parseIntStrict (tok : String) : Except String Int :=
  match tok.toInt? with
  | some v => .ok v
  | none => .error s!"invalid Int: '{tok}'"

private def parseNatStrict (tok : String) : Except String Nat :=
  match tok.toNat? with
  | some v => .ok v
  | none => .error s!"invalid Nat: '{tok}'"

private def parseIntCSV (s : String) : Except String (List Int) := do
  if s.isEmpty then
    return []
  let parts := s.splitOn ","
  let mut acc : Array Int := #[]
  for p in parts do
    acc := acc.push (← parseIntStrict p)
  return acc.toList

private def parseTrackedPair (tok : String) : Except String TrackedVal := do
  match tok.splitOn ":" with
  | [vs, es] =>
      let v ← parseIntStrict vs
      let e ← parseNatStrict es
      return ⟨v, e⟩
  | _ => .error s!"invalid val:err token: '{tok}'"

private def parseScoresField (s : String) : Except String (List TrackedVal) := do
  if s.isEmpty then
    return []
  let parts := s.splitOn " "
  let mut acc : Array TrackedVal := #[]
  for p in parts do
    if !p.isEmpty then
      acc := acc.push (← parseTrackedPair p)
  return acc.toList

private def parseBlock (s : String) : Except String QuantBlock := do
  match s.splitOn ":" with
  | [ss, es, cs] =>
      let scale ← parseIntStrict ss
      let err ← parseNatStrict es
      let coords ← parseIntCSV cs
      return { scale, err, coords, len := coords.length }
  | _ => .error s!"invalid block spec: '{s}'"

private def parseDocBlocks (s : String) : Except String QuantDoc := do
  if s.isEmpty then
    return { blocks := [] }
  let parts := s.splitOn ";"
  let mut acc : Array QuantBlock := #[]
  for p in parts do
    if !p.isEmpty then
      acc := acc.push (← parseBlock p)
  return { blocks := acc.toList }

private def joinNatCSV (ns : List Nat) : String :=
  String.intercalate "," (ns.map toString)

private def formatScoresLine (qid : String) (scores : List TrackedVal) : String :=
  let pairs := scores.map fun tv => s!"{tv.val}:{tv.err}"
  s!"S\t{qid}\t" ++ String.intercalate " " pairs

private def formatVerdictLine (qid : String) (totalCount : Nat) (v : Top1Verdict) : String :=
  match v with
  | .empty =>
      s!"{qid}\tEMPTY\t-1\t0\t0\t0\t{totalCount}\t"
  | .certifiedSafe topIdx topScore =>
      let pruned := totalCount - 1
      s!"{qid}\tSAFE\t{topIdx}\t{topScore.val}\t{topScore.err}\t{pruned}\t{totalCount}\t"
  | .ambiguous topIdx topScore ov =>
      let fallback := topIdx :: ov
      let pruned := totalCount - fallback.length
      s!"{qid}\tAMBIG\t{topIdx}\t{topScore.val}\t{topScore.err}\t{pruned}\t{totalCount}\t{joinNatCSV fallback}"

private def sliceByLengths : List Nat → List Int → List (List Int)
  | [], _ => []
  | len :: lens, xs =>
      let chunk := xs.take len
      let rest := xs.drop len
      chunk :: sliceByLengths lens rest

private def scoreDocBlocks : List (List Int) → List QuantBlock → List TrackedVal
  | [], _ => []
  | _, [] => []
  | qb :: qbs, db :: dbs =>
      trackedDotScaled qb db.coords db.scale db.err :: scoreDocBlocks qbs dbs

private def runTopKMode (k : Nat) (uniform : Bool) : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | [qid, scoresField] =>
        match parseScoresField scoresField with
        | .error msg =>
            stderr.putStrLn s!"error on line {lineNo}: {msg}"
            return 1
        | .ok scores =>
            let effScores := if uniform then uniformizeErr scores else scores
            let res := certifyTopK k effScores
            let status := if res.boundary.isEmpty then "SAFE" else "AMBIG"
            let pruned := scores.length - (res.sureWinners.length + res.boundary.length)
            stdout.putStrLn s!"{qid}\t{status}\t{res.tau}\t{res.sigma}\t{pruned}\t{scores.length}\t{joinNatCSV res.sureWinners}\t{joinNatCSV res.boundary}"
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: expected '<qid>\\t<scores>'"
        return 1
  stdout.flush
  return 0

private def runScoresMode (uniform : Bool) : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | [qid, scoresField] =>
        match parseScoresField scoresField with
        | .error msg =>
            stderr.putStrLn s!"error on line {lineNo}: {msg}"
            return 1
        | .ok scores =>
            let effScores := if uniform then uniformizeErr scores else scores
            let verdict := certifyTop1 effScores
            stdout.putStrLn (formatVerdictLine qid scores.length verdict)
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: expected '<qid>\\t<scores>'"
        return 1
  stdout.flush
  return 0

private def runDotBlockwiseMode (uniform emitScores : Bool) : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut docs : Array QuantDoc := #[]
  let mut blockLens : List Nat := []
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | ["D", _docIdxStr, blocksStr] =>
        match parseDocBlocks blocksStr with
        | .error msg =>
            stderr.putStrLn s!"error on line {lineNo}: {msg}"
            return 1
        | .ok doc =>
            if docs.isEmpty then
              blockLens := doc.blocks.map (·.len)
            docs := docs.push doc
    | ["Q", qid, qStr] =>
        match parseIntCSV qStr with
        | .error msg =>
            stderr.putStrLn s!"error on line {lineNo}: {msg}"
            return 1
        | .ok qVec =>
            let qBlocks := sliceByLengths blockLens qVec
            let mut scoreArr : Array TrackedVal := Array.mkEmpty docs.size
            for doc in docs do
              let tv := sumTracked (scoreDocBlocks qBlocks doc.blocks)
              scoreArr := scoreArr.push tv
            let scores := scoreArr.toList
            let effScores := if uniform then uniformizeErr scores else scores
            if emitScores then
              stdout.putStrLn (formatScoresLine qid effScores)
            let verdict := certifyTop1 effScores
            stdout.putStrLn (formatVerdictLine qid scores.length verdict)
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: expected 'D\\t<idx>\\t<blocks>' or 'Q\\t<qid>\\t<coords>'"
        return 1
  stdout.flush
  return 0

private def runWalReplayMode : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut state : WalStore String String String := []
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | ["U", id, vecTag, plTag] =>
        state := applyOp state (.upsert id vecTag plTag)
    | ["D", id] =>
        state := applyOp state (.delete id)
    | ["P", id, plTag] =>
        state := applyOp state (.updatePayload id plTag)
    | ["X"] =>
        state := applyOp state .clear
    | ["C"] =>
        -- Checkpoint preserves live observational state (`checkpoint_sound`)
        state := state
    | ["K"] =>
        state := compact state
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: expected 'U\\t<id>\\t<vecTag>\\t<plTag>', 'D\\t<id>', 'P\\t<id>\\t<plTag>', 'X', 'C', or 'K'"
        return 1
  for (id, vecTag, plTag) in liveEntries state do
    stdout.putStrLn s!"L\t{id}\t{vecTag}\t{plTag}"
  stdout.flush
  return 0

private def runSparseLayersMode (k : Nat) : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut layers : Array (Array Nat) := #[]
  let mut scores : Array Nat := #[]
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | ["L"] => layers := layers.push #[]
    | ["S", slotS, scoreS] =>
        match slotS.toNat?, scoreS.toNat?, layers.size with
        | some slot, some sc, n + 1 =>
            layers := layers.modify n (·.push slot)
            if scores.size ≤ slot then
              scores := scores ++ Array.replicate (slot + 1 - scores.size) 0
            scores := scores.set! slot sc
        | _, _, _ =>
            stderr.putStrLn s!"error on line {lineNo}: expected 'S\t<slot>\t<score>' after 'L'"
            return 1
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: expected 'L' or 'S\t<slot>\t<score>'"
        return 1
  let sc := fun s => scores.getD s 0
  let parts := layers.toList.map Array.toList
  let got := topTies sc k (layersCands (exactLayers sc k parts))
  if got != topTies sc k (concatAll parts) then
    stderr.putStrLn "layered top-k with ties differs from the top-k over all slots"
    return 1
  for s in got do
    stdout.putStrLn s!"H\t{s}"
  stdout.flush
  return 0

private def parseMetricKind (kind params : String) : Except String MetricKind := do
  let ps ← (params.splitOn ",").mapM parseNatStrict
  match kind, ps with
  | "D", [n] => return .dot n
  | "L", [a, n, u] => return .l2 a n u
  | "H", [w, c, sp] => return .hybrid w c sp
  | _, _ => .error s!"invalid metric kind/params: '{kind}' '{params}'"

private def parseCut (tok : String) : Except String (Option Int) :=
  if tok == "-" then .ok none else (parseIntStrict tok).map some

private def parseBit (tok : String) : Except String Bool :=
  match tok with
  | "0" => .ok false
  | "1" => .ok true
  | _ => .error s!"invalid bit: '{tok}'"

private def bitStr (b : Bool) : String := if b then "1" else "0"

private def checkMetricLine (fields : List String) : Except String String := do
  match fields with
  | [id, kind, params, sh, vs, es, cs, cqs, rqs, sks] =>
      let m ← parseMetricKind kind params
      let s ← parseNatStrict sh
      let v ← parseIntStrict vs
      let e ← parseNatStrict es
      let cut ← parseCut cs
      let st : MetricStep := ⟨← parseIntStrict cqs, ← parseNatStrict rqs, ← parseBit sks⟩
      if decide (StepOk m s v e cut st) then
        return s!"{id}\tOK"
      let P := 2 ^ s
      let fl := decide (FloorCert P (m.key v) st.cq)
      let ra := decide (RadiusCert P (m.radius e) st.rq2)
      let sk := st.skip == skipSpec P (m.key (v + Int.ofNat e)) cut
      return s!"{id}\tFAIL\t{bitStr fl}\t{bitStr ra}\t{bitStr sk}"
  | _ => .error "expected 10 tab-separated fields"

private def parseNatPair (tok : String) : Except String (Nat × Nat) := do
  match tok.splitOn ":" with
  | [a, b] => return (← parseNatStrict a, ← parseNatStrict b)
  | _ => .error s!"invalid Nat:Nat token: '{tok}'"

private def parseBlockKind (kind : String) : Except String BlockKind := do
  match kind.splitOn "," with
  | ["D"] => return .dot
  | ["L", a] => return .l2 (← parseNatStrict a)
  | _ => .error s!"invalid block kind: '{kind}'"

private def checkBlockLine (fields : List String) : Except String String := do
  match fields with
  | [id, kind, sh, los, his, ms, ds, cs, sks, docsS] =>
      let b ← parseBlockKind kind
      let s ← parseNatStrict sh
      let lo ← parseNatStrict los
      let hi ← parseNatStrict his
      let m ← parseNatStrict ms
      let d ← parseIntStrict ds
      let cut ← parseCut cs
      let skip ← parseBit sks
      let docs ← (docsS.splitOn " ").mapM parseNatPair
      if decide (BlockOk b s lo hi m d cut docs skip) then
        return s!"{id}\tOK"
      let bounds := decide (BoundsCert lo hi m docs)
      let sk := skip == skipSpec (2 ^ s) (b.key lo hi m d) cut
      return s!"{id}\tFAIL\t{bitStr bounds}\t{bitStr sk}"
  | _ => .error "expected 10 tab-separated fields"

private def checkHybridBlockLine (fields : List String) : Except String String := do
  match fields with
  | [id, ws, cs, sh, smaxs, ds, cuts, sks, scoresS] =>
      let W ← parseNatStrict ws
      let C ← parseNatStrict cs
      let s ← parseNatStrict sh
      let sMax ← parseNatStrict smaxs
      let d ← parseIntStrict ds
      let cut ← parseCut cuts
      let skip ← parseBit sks
      let toks := if scoresS.isEmpty then [] else scoresS.splitOn " "
      let scores ← toks.mapM parseNatStrict
      if decide (HybridBlockOk W C s sMax d cut scores skip) then
        return s!"{id}\tOK"
      let bounds := decide (SparseBoundsCert sMax scores)
      let sk := skip == skipSpec (2 ^ s) (hybridBlockKey W C sMax d) cut
      return s!"{id}\tFAIL\t{bitStr bounds}\t{bitStr sk}"
  | _ => .error "expected 9 tab-separated fields"

private def checkCosineSkipLine (fields : List String) : Except String String := do
  match fields with
  | [id, cs, es, ts] =>
      let want := lazyVThresh (← parseCut cs) (← parseNatStrict es)
      if (← parseIntStrict ts) = want then
        return s!"{id}\tOK"
      return s!"{id}\tFAIL\t{want}"
  | _ => .error "expected 4 tab-separated fields"

private def parseWrapBlock (s : String) : Except String Int := do
  match s.splitOn ":" with
  | [qScale, zp, step, qs, cs] =>
      return asymBlockDotShifted (← parseIntCSV qs) (← parseIntCSV cs) (← parseIntStrict qScale)
        (← parseIntStrict zp) (← parseIntStrict step)
  | _ => .error s!"invalid block: '{s}'"

private def checkWrapLine (fields : List String) : Except String String := do
  match fields with
  | [id, rs, blocksS] =>
      let r ← parseIntStrict rs
      let x := sumInt (← (blocksS.splitOn ";").mapM parseWrapBlock)
      let fits := bitStr (decide (-2147483648 ≤ x ∧ x < 2147483648))
      let verdict :=
        if r = x then "EXACT"
        else if decide (WrapOk x r ((r - x) / 4294967296)) then "WRAP"
        else "FAIL"
      return s!"{id}\t{verdict}\t{fits}"
  | _ => .error "expected 3 tab-separated fields"

/-- `floor` comes from core `Int` division; `SearchOk` checks it. -/
private def parseSearchDoc (P : Nat) (tok : String) : Except String SearchDoc := do
  match tok.splitOn ":" with
  | [ids, keys, v1, e1, v2, e2] =>
      let key ← parseIntStrict keys
      return { doc := (← parseNatStrict ids, key), floor := Int.fdiv key (Int.ofNat P)
               first := ⟨← parseIntStrict v1, ← parseNatStrict e1⟩
               second := ⟨← parseIntStrict v2, ← parseNatStrict e2⟩ }
  | _ => .error s!"invalid document: '{tok}'"

private def checkSearchLine (fields : List String) : Except String String := do
  match fields with
  | [qid, ks, ls, sh, docsS] =>
      let P := 2 ^ (← parseNatStrict sh)
      let toks := if docsS.isEmpty then [] else docsS.splitOn " "
      let ds ← toks.mapM (parseSearchDoc P)
      if decide (SearchOk P ds) then
        let o := searchRun (← parseNatStrict ks) (← parseNatStrict ls) ds
        let ids := fun (l : List Keyed) => joinNatCSV (l.map Prod.fst)
        return s!"{qid}\tOK\t{bitStr o.refined}\t{o.tau}\t{o.sigma}\t{o.winners}\t{o.boundary}\t{ids o.top}\t{ids o.ties}"
      let intervals := decide (AllDocsOk P ds)
      let distinct := decide (DistinctIds (ds.map SearchDoc.doc))
      return s!"{qid}\tFAIL\t{bitStr intervals}\t{bitStr distinct}"
  | _ => .error "expected 5 tab-separated fields"

/-- Answers each stdin line with `check` of its tab-separated fields. -/
private def runCheckMode (check : List String → Except String String) : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match check (line.splitOn "\t") with
    | .error msg =>
        stderr.putStrLn s!"error on line {lineNo}: {msg}"
        return 1
    | .ok out => stdout.putStrLn out
  stdout.flush
  return 0

private def parseNatCSV (s : String) : Except String (List Nat) := do
  if s.isEmpty then
    return []
  let parts := s.splitOn ","
  let mut acc : Array Nat := #[]
  for p in parts do
    acc := acc.push (← parseNatStrict p)
  return acc.toList

private def insertNatAsc (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertNatAsc x ys

private def sortNatAsc : List Nat → List Nat
  | [] => []
  | x :: xs => insertNatAsc x (sortNatAsc xs)

private def fracBeforeBool (a b : Frac) : Bool :=
  decide (b.num * a.den < a.num * b.den) ||
    (decide (a.num * b.den = b.num * a.den) && decide (a.id < b.id))

private def insertFrac (x : Frac) : List Frac → List Frac
  | [] => [x]
  | y :: ys => if fracBeforeBool x y then x :: y :: ys else y :: insertFrac x ys

private def sortFracs : List Frac → List Frac
  | [] => []
  | x :: xs => insertFrac x (sortFracs xs)

private def checkRrfLine (fields : List String) : Except String String := do
  match fields with
  | [qid, ks, lims, listsS] =>
      let k ← parseNatStrict ks
      let lim ← parseNatStrict lims
      let listToks := if listsS.isEmpty then [] else listsS.splitOn ";"
      let mut lists : Array (Nat × List Nat) := #[]
      for tok in listToks do
        match tok.splitOn ":" with
        | [ws, idsS] =>
            let w ← parseNatStrict ws
            let ids ← parseNatCSV idsS
            lists := lists.push (w, ids)
        | _ => throw s!"invalid rrf list: '{tok}'"
      -- Gather distinct ids in appearance order and accumulate `(w, k + rank + 1)` terms per id.
      let mut entries : Array (Nat × Array (Nat × Nat)) := #[]
      for (w, ids) in lists do
        let mut rank : Nat := 0
        for id in ids do
          let q := k + rank + 1
          let mut found := false
          for i in [:entries.size] do
            if entries[i]!.1 == id then
              entries := entries.modify i fun (kId, ts) => (kId, ts.push (w, q))
              found := true
              break
          if !found then
            entries := entries.push (id, #[(w, q)])
          rank := rank + 1
      let mut fracs : List Frac := []
      for (id, tsArr) in entries do
        let ts := tsArr.toList
        let (num, den) := sumTerms ts
        if (num, den) != (commonNum ts, commonDen ts) then
          throw s!"sumTerms mismatch for id {id}"
        fracs := { num, den, id } :: fracs
      let top := (sortFracs fracs).take lim
      let items := top.map fun f => s!"{f.id}:{f.num}:{f.den}"
      return s!"{qid}\t{String.intercalate "," items}"
  | _ => .error "expected 4 tab-separated fields"

private def parseOptNat (tok : String) : Except String (Option Nat) :=
  if tok == "-" then .ok none else (parseNatStrict tok).map some

private def runTtlMode : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut state : WalStore String String (String × Option Nat) := []
  let ex : String × Option Nat → Option Nat := Prod.snd
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | ["U", id, vecTag, plTag, expTok] =>
        match parseOptNat expTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok exp => state := applyOp state (.upsert id vecTag (plTag, exp))
    | ["D", id] => state := applyOp state (.delete id)
    | ["P", id, plTag, expTok] =>
        match parseOptNat expTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok exp => state := applyOp state (.updatePayload id (plTag, exp))
    | ["X"] => state := applyOp state .clear
    | ["K"] => state := compact state
    | ["G", nowTok] =>
        match parseNatStrict nowTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok now =>
            let purged := (expiredIds (expiresAlive ex) now state (liveIds state)).length
            state := purge (expiresAlive ex) now state
            stdout.putStrLn s!"P\t{now}\t{purged}"
    | ["R", nowTok] =>
        match parseNatStrict nowTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok now =>
            let mut out : Array String := #[]
            for (id, vecTag, pl) in liveEntries state do
              match lookupAt (expiresAlive ex) now state id with
              | some _ => out := out.push s!"{id}:{vecTag}:{pl.1}"
              | none => pure ()
            stdout.putStrLn s!"V\t{now}\t{String.intercalate " " out.toList}"
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: invalid ttl script line"
        return 1
  stdout.flush
  return 0

private def parseCompactWalOp (tok : String) : Except String (WalOp String String String) :=
  match tok.splitOn ":" with
  | ["U", id, v, p] => .ok (.upsert id v p)
  | ["D", id] => .ok (.delete id)
  | ["P", id, p] => .ok (.updatePayload id p)
  | ["X"] => .ok .clear
  | _ => .error s!"invalid wal op token: '{tok}'"

private def formatLiveEntries (st : WalStore String String String) : String :=
  String.intercalate " " ((liveEntries st).map fun (id, v, p) => s!"{id}:{v}:{p}")

private def runCallsMode : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut calls : Array (List (WalOp String String String)) := #[]
  let mut lineNo : Nat := 0
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | ["C", opsS] =>
        let toks := if opsS.isEmpty then [] else opsS.splitOn ";"
        match toks.mapM parseCompactWalOp with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok ops => calls := calls.push ops
    | ["T", tag, nTok] =>
        match parseNatStrict nTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok n =>
            let frames := encodeCalls calls.toList
            let recovered := recoverWhole (frames.take n) []
            let st := replay ([] : WalStore String String String) recovered
            stdout.putStrLn s!"O\t{tag}\t{formatLiveEntries st}"
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: expected 'C\\t<ops>' or 'T\\t<tag>\\t<n>'"
        return 1
  stdout.flush
  return 0

private def checkDotL2Line (fields : List String) : Except String String := do
  match fields with
  | [id, qS, qHatS, dS, dHatS, qBS, rBS, qResBS, dHatBS, v1S, e1S, v15S, e15S] =>
      let q ← parseIntCSV qS
      let qHat ← parseIntCSV qHatS
      let d ← parseIntCSV dS
      let dHat ← parseIntCSV dHatS
      let qB ← parseNatStrict qBS
      let rB ← parseNatStrict rBS
      let qResB ← parseNatStrict qResBS
      let dHatB ← parseNatStrict dHatBS
      let v1 ← parseIntStrict v1S
      let e1 ← parseNatStrict e1S
      let v15 ← parseIntStrict v15S
      let e15 ← parseNatStrict e15S
      let okLen := q.length == d.length && q.length == qHat.length && d.length == dHat.length
      let okNorms :=
        decide (normSqNat q ≤ qB * qB) &&
        decide (normSqNat (vecSub d dHat) ≤ rB * rB) &&
        decide (normSqNat (vecSub q qHat) ≤ qResB * qResB) &&
        decide (normSqNat dHat ≤ dHatB * dHatB)
      let exact := exactDot q d
      let okS1 :=
        decide (v1 = exactDot qHat dHat) &&
        decide (e1 = qResB * dHatB + qB * rB) &&
        decide (TrackedVal.contains ⟨v1, e1⟩ exact)
      let okS15 :=
        decide (v15 = exactDot q dHat) &&
        decide (e15 = qB * rB) &&
        decide (TrackedVal.contains ⟨v15, e15⟩ exact)
      if okLen && okNorms && okS1 && okS15 then
        return s!"{id}\tOK"
      return s!"{id}\tFAIL\t{bitStr okLen}\t{bitStr okNorms}\t{bitStr okS1}\t{bitStr okS15}"
  | _ => .error "expected 13 tab-separated fields"

private def checkStreamingLine (fields : List String) : Except String String := do
  match fields with
  | [qid, ks, segsS] =>
      let k ← parseNatStrict ks
      let segToks := if segsS.isEmpty then [] else segsS.splitOn "|"
      let mut allScores : Array TrackedVal := #[]
      let mut segs : Array (List Doc) := #[]
      for segS in segToks do
        let tvs ← parseScoresField segS
        let mut docs : Array Doc := #[]
        for tv in tvs do
          docs := docs.push (allScores.size, tv)
          allScores := allScores.push tv
        segs := segs.push docs.toList
      let scores := allScores.toList
      let cert := certifyTopK k scores
      let cw := sortNatAsc cert.sureWinners
      let cb := sortNatAsc cert.boundary
      if k > 0 && k ≤ scores.length then
        let rFwd := (scanSegmented k segs.toList).finalize k scores.length
        let rRev := (scanSegmentedRev k segs.toList).finalize k scores.length
        let okFwd := rFwd.tau == cert.tau && rFwd.sigma == cert.sigma &&
          sortNatAsc rFwd.sureWinners == cw && sortNatAsc rFwd.boundary == cb
        let okRev := rRev.tau == cert.tau && rRev.sigma == cert.sigma &&
          sortNatAsc rRev.sureWinners == cw && sortNatAsc rRev.boundary == cb
        if !okFwd || !okRev then
          return s!"{qid}\tFAIL\t{bitStr okFwd}\t{bitStr okRev}"
      return s!"{qid}\tOK\t{cert.tau}\t{cert.sigma}\t{joinNatCSV cw}\t{joinNatCSV cb}"
  | _ => .error "expected 3 tab-separated fields"

private def runDeltaMode : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let mut refStore : WalStore String String String := []
  let mut mainStore : WalStore String String String := []
  let mut mainMap : String → Option (String × String) := lookup []
  let mut chunks : Array (Delta String (String × String)) := #[]
  let mut lineNo : Nat := 0
  let applyAllChunks (m : String → Option (String × String))
      (cs : Array (Delta String (String × String))) : String → Option (String × String) :=
    let combined := cs.foldl Delta.seq Delta.empty
    combined.get m
  while true do
    let raw ← stdin.getLine
    if raw.isEmpty then
      break
    lineNo := lineNo + 1
    let line := stripLineEnd raw
    if line.isEmpty then
      continue
    match line.splitOn "\t" with
    | ["M", opTok] =>
        match parseCompactWalOp opTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok op =>
            refStore := applyOp refStore op
            mainStore := applyOp mainStore op
            mainMap := lookup mainStore
    | ["NEW"] =>
        chunks := chunks.push Delta.empty
    | ["W", opTok] =>
        match parseCompactWalOp opTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok op =>
            refStore := applyOp refStore op
            if chunks.isEmpty then
              chunks := #[Delta.empty]
            let idx := chunks.size - 1
            let base := applyAllChunks mainMap (chunks.extract 0 idx)
            let cur := chunks.getD idx Delta.empty
            chunks := chunks.set! idx (deltaBuild base cur [op])
    | ["MERGE"] =>
        if chunks.size ≥ 2 then
          let b := chunks.getD (chunks.size - 1) Delta.empty
          let rest := chunks.pop
          let a := rest.getD (rest.size - 1) Delta.empty
          chunks := rest.pop.push (Delta.seq a b)
    | ["FOLD", nTok] =>
        match parseNatStrict nTok with
        | .error msg => stderr.putStrLn s!"error on line {lineNo}: {msg}"; return 1
        | .ok n =>
            let k := if n ≤ chunks.size then n else chunks.size
            let pref := (chunks.extract 0 k).foldl Delta.seq Delta.empty
            mainMap := pref.get mainMap
            chunks := chunks.extract k chunks.size
    | ["Q", idsS] =>
        let ids := if idsS.isEmpty then [] else idsS.splitOn ","
        let deltaView := applyAllChunks mainMap chunks
        let mut out : Array String := #[]
        for id in ids do
          let got := deltaView id
          let want := lookup refStore id
          if got != want then
            stderr.putStrLn s!"delta mismatch on id '{id}'"
            return 1
          match got with
          | some (v, p) => out := out.push s!"{id}={v}:{p}"
          | none => pure ()
        stdout.putStrLn s!"R\t{String.intercalate " " out.toList}"
    | _ =>
        stderr.putStrLn s!"error on line {lineNo}: invalid delta script line"
        return 1
  stdout.flush
  return 0

private def setOfSlots (slots : List Nat) (s : Nat) : Bool :=
  slots.any (· == s)

private def slotsWhere (n : Nat) (p : Nat → Bool) : List Nat :=
  Id.run do
    let mut acc : Array Nat := #[]
    for i in [:n] do
      if p i then
        acc := acc.push i
    return acc.toList

private def checkLayersLine (fields : List String) : Except String String := do
  match fields with
  | ["P3", id, nTok, mainS, layersS] =>
      let n ← parseNatStrict nTok
      let (mDef, mUnc) ← match mainS.splitOn ":" with
        | [dS, uS] => pure (← parseNatCSV dS, ← parseNatCSV uS)
        | _ => throw s!"invalid main Plan3: '{mainS}'"
      let mainPlan : Plan3 := ⟨setOfSlots mDef, setOfSlots mUnc⟩
      let layerToks := if layersS.isEmpty then [] else layersS.splitOn ";"
      let mut rawLayers : Array ((Nat → Bool) × Plan3) := #[]
      for tok in layerToks do
        match tok.splitOn ":" with
        | [tS, dS, uS] =>
            let t := setOfSlots (← parseNatCSV tS)
            let p : Plan3 := ⟨setOfSlots (← parseNatCSV dS), setOfSlots (← parseNatCSV uS)⟩
            rawLayers := rawLayers.push (t, p)
        | _ => throw s!"invalid P3 layer: '{tok}'"
      let mut okDisj := true
      let mut okConf := true
      for s in [:n] do
        if mainPlan.definite s && mainPlan.uncertain s then
          okDisj := false
      let mut acc := mainPlan
      for (t, lp) in rawLayers do
        for s in [:n] do
          if lp.definite s && lp.uncertain s then
            okDisj := false
          if (lp.definite s || lp.uncertain s) && !t s then
            okConf := false
        acc := overlay3 acc t lp
      for s in [:n] do
        if acc.definite s && acc.uncertain s then
          okDisj := false
      if !okDisj || !okConf then
        return s!"{id}\tFAIL\t{bitStr okDisj}\t{bitStr okConf}"
      return s!"{id}\tOK\t{joinNatCSV (slotsWhere n acc.definite)}\t{joinNatCSV (slotsWhere n acc.uncertain)}"
  | ["P2", id, nTok, mainS, layersS] =>
      let n ← parseNatStrict nTok
      let mut acc : Nat → Bool := setOfSlots (← parseNatCSV mainS)
      let layerToks := if layersS.isEmpty then [] else layersS.splitOn ";"
      let mut okConf := true
      for tok in layerToks do
        match tok.splitOn ":" with
        | [tS, lS] =>
            let t := setOfSlots (← parseNatCSV tS)
            let l := setOfSlots (← parseNatCSV lS)
            for s in [:n] do
              if l s && !t s then
                okConf := false
            acc := overlay acc t l
        | _ => throw s!"invalid P2 layer: '{tok}'"
      if !okConf then
        return s!"{id}\tFAIL"
      return s!"{id}\tOK\t{joinNatCSV (slotsWhere n acc)}"
  | _ => .error "expected 'P3\\t...' or 'P2\\t...'"

private def checkEq {α : Type} [DecidableEq α] [Repr α] (name : String) (actual expected : α) : IO Bool := do
  if actual = expected then
    return true
  else
    IO.eprintln s!"FAIL [{name}]: got {repr actual}, expected {repr expected}"
    return false

private def runSelfTest : IO UInt32 := do
  let mut ok := true
  -- 1. Empty and singleton boundary tests
  ok := ok && (← checkEq "empty" (certifyTop1 []) .empty)
  ok := ok && (← checkEq "singleton" (certifyTop1 [⟨10, 2⟩]) (.certifiedSafe 0 ⟨10, 2⟩))

  -- 2. Clear margin vs exact boundary tie vs 1-unit safe margin
  ok := ok && (← checkEq "clear_margin"
    (certifyTop1 [⟨10, 1⟩, ⟨15, 1⟩, ⟨8, 2⟩])
    (.certifiedSafe 1 ⟨15, 1⟩))
  ok := ok && (← checkEq "exact_boundary_tie"
    (certifyTop1 [⟨13, 1⟩, ⟨15, 1⟩])
    (.ambiguous 1 ⟨15, 1⟩ [0]))
  ok := ok && (← checkEq "one_unit_margin"
    (certifyTop1 [⟨12, 1⟩, ⟨15, 1⟩])
    (.certifiedSafe 1 ⟨15, 1⟩))

  -- 3. Deterministic tie-break (smallest index wins when `.val` ties)
  ok := ok && (← checkEq "tie_break_smallest_idx"
    (certifyTop1 [⟨15, 1⟩, ⟨15, 1⟩, ⟨0, 0⟩])
    (.ambiguous 0 ⟨15, 1⟩ [1]))

  -- 4. Heterogeneous candidate pruning
  ok := ok && (← checkEq "heterogeneous_pruning"
    (certifyTop1 [⟨10, 0⟩, ⟨15, 1⟩, ⟨13, 2⟩, ⟨5, 1⟩])
    (.ambiguous 1 ⟨15, 1⟩ [2]))

  -- 5. Heterogeneous Fishburn interval order vs uniform semiorder witness
  let hetWitness : List TrackedVal := [⟨0, 0⟩, ⟨10, 1⟩, ⟨6, 0⟩, ⟨0, 5⟩]
  ok := ok && (← checkEq "het_vs_uni_fishburn"
    (certifyTop1 hetWitness)
    (.certifiedSafe 1 ⟨10, 1⟩))
  ok := ok && (← checkEq "het_vs_uni_semiorder"
    (certifyTop1 (uniformizeErr hetWitness))
    (.ambiguous 1 ⟨10, 5⟩ [0, 2, 3]))

  -- 6. Negative scores & negative coordinates
  ok := ok && (← checkEq "negative_scores_safe"
    (certifyTop1 [⟨-20, 2⟩, ⟨-10, 3⟩, ⟨-16, 2⟩])
    (.certifiedSafe 1 ⟨-10, 3⟩))
  ok := ok && (← checkEq "negative_scores_boundary"
    (certifyTop1 [⟨-15, 2⟩, ⟨-10, 3⟩])
    (.ambiguous 1 ⟨-10, 3⟩ [0]))

  -- 7. trackedDotScaled vs trackedDotExactInput bit-for-bit consistency (with negative coords)
  let q : List Int := [3, -5, 7, -2]
  let dq : List Int := [-4, 6, 1, -3]
  let scale : Int := 17
  let eCoord : Nat := 9
  let scaledRes := trackedDotScaled q dq scale eCoord
  let expandedDs : List TrackedVal := dq.map fun c => ⟨scale * c, eCoord⟩
  let exactInputRes := trackedDotExactInput q expandedDs
  ok := ok && (← checkEq "dot_scaled_vs_exact_input" scaledRes exactInputRes)

  -- 8. Blockwise sumTracked consistency against flat trackedDotExactInput
  let qB0 : List Int := [3, -5]
  let qB1 : List Int := [7, -2]
  let dB0 : List Int := [-4, 6]
  let dB1 : List Int := [1, -3]
  let s0 : Int := 17
  let e0 : Nat := 9
  let s1 : Int := 5
  let e1 : Nat := 3
  let blockRes := sumTracked [trackedDotScaled qB0 dB0 s0 e0, trackedDotScaled qB1 dB1 s1 e1]
  let flatDs : List TrackedVal :=
    (dB0.map fun c => ⟨s0 * c, e0⟩) ++ (dB1.map fun c => ⟨s1 * c, e1⟩)
  let flatRes := trackedDotExactInput (qB0 ++ qB1) flatDs
  ok := ok && (← checkEq "blockwise_sumTracked_vs_flat" blockRes flatRes)

  -- 9. True-value containment sanity check
  let dTrue : List Int := [-60, 108, 2, -13]  -- within ±9 of [-68, 102] and ±3 of [5, -15]
  let trueDot := exactDot (qB0 ++ qB1) dTrue
  let diff := (trueDot - blockRes.val).natAbs
  ok := ok && (← checkEq "blockwise_contains_true_dot" (decide (diff ≤ blockRes.err)) true)

  -- 10. Asymmetric block dot product exactness + Cauchy-Schwarz L2 check
  let qAsym : List Int := [11, -7, 4, -9]
  let dqAsym : List Int := [0, 3, 2, 1]
  let zpAsym : Int := -20
  let stepAsym : Int := 13
  let fastAsym := asymBlockDot qAsym dqAsym zpAsym stepAsym
  let reconAsym := reconstructAsym zpAsym stepAsym dqAsym
  ok := ok && (← checkEq "asym_block_dot_eq" fastAsym (exactDot qAsym reconAsym))

  -- 11. Top-k trichotomy boundary checks (W_sure, B, L_sure)
  let rSafe := certifyTopK 2 [⟨100, 2⟩, ⟨90, 2⟩, ⟨50, 2⟩, ⟨40, 2⟩]
  ok := ok && (← checkEq "topk_safe_winners" rSafe.sureWinners [0, 1])
  ok := ok && (← checkEq "topk_safe_boundary" rSafe.boundary [])

  let rTie := certifyTopK 2 [⟨100, 2⟩, ⟨60, 5⟩, ⟨50, 5⟩, ⟨10, 2⟩]
  ok := ok && (← checkEq "topk_tie_winners" rTie.sureWinners [0])
  ok := ok && (← checkEq "topk_tie_boundary" rTie.boundary [1, 2])

  let rMargin := certifyTopK 2 [⟨100, 2⟩, ⟨60, 5⟩, ⟨49, 5⟩, ⟨10, 2⟩]
  ok := ok && (← checkEq "topk_margin_winners" rMargin.sureWinners [0, 1])
  ok := ok && (← checkEq "topk_margin_boundary" rMargin.boundary [])

  -- 11b. Top-k edge cases: k = 0 and empty score lists match Rust `certify_topk_scores`
  let rZero := certifyTopK 0 [⟨10, 2⟩, ⟨-5, 1⟩]
  ok := ok && (← checkEq "topk_zero_tau_sigma" (rZero.tau, rZero.sigma) (0, 0))
  ok := ok && (← checkEq "topk_zero_classes" (rZero.sureWinners, rZero.boundary) ([], []))
  let rNil := certifyTopK 3 []
  ok := ok && (← checkEq "topk_nil_tau_sigma" (rNil.tau, rNil.sigma) (0, 0))
  ok := ok && (← checkEq "topk_nil_classes" (rNil.sureWinners, rNil.boundary) ([], []))

  -- 12. Wal.Model replay, checkpoint homomorphism, crash prefix split, & compact equivalence
  let walHead : List (WalOp String String String) :=
    [.upsert "a" "v1" "p1", .upsert "b" "v2" "p2", .upsert "a" "v3" "p3"]
  let walTail : List (WalOp String String String) := [.delete "b", .upsert "c" "v4" "p4"]
  let sFull := replay ([] : WalStore String String String) (walHead ++ walTail)
  let sCkpt := replay (compact (replay [] walHead)) walTail
  ok := ok && (← checkEq "wal_compact_replay_a" (lookup sCkpt "a") (lookup sFull "a"))
  ok := ok && (← checkEq "wal_compact_replay_b" (lookup sCkpt "b") none)
  ok := ok && (← checkEq "wal_crash_prefix_split"
    (liveEntries (replay (replay [] ((walHead ++ walTail).take 3)) ((walHead ++ walTail).drop 3)))
    (liveEntries sFull))
  ok := ok && (← checkEq "wal_compact_no_tombstones" (noTombstones (compact sFull)) true)

  -- 13. Wal.Model UpdatePayload (keeps vector, missing id no-op) & Clear (resets history)
  let sUpd := replay sFull [.updatePayload "a" "q3", .updatePayload "b" "qb", .updatePayload "zz" "qz"]
  ok := ok && (← checkEq "wal_update_payload_keeps_vec" (lookup sUpd "a") (some ("v3", "q3")))
  ok := ok && (← checkEq "wal_update_payload_deleted_noop" (lookup sUpd "b") none)
  ok := ok && (← checkEq "wal_update_payload_missing_noop" (lookup sUpd "zz") none)
  ok := ok && (← checkEq "wal_update_payload_compact"
    (liveEntries (compact sUpd)) [("a", "v3", "q3"), ("c", "v4", "p4")])
  let sClr := replay sUpd [.clear, .upsert "a" "v9" "p9", .updatePayload "c" "qc"]
  ok := ok && (← checkEq "wal_clear_resets" (liveEntries sClr) [("a", "v9", "p9")])
  ok := ok && (← checkEq "wal_clear_reupsert" (lookup sClr "a") (some ("v9", "p9")))

  -- 14. Metric step checker: floor (not truncation) of negative centres, `+ 2` radius,
  --     strict skip at an exact tie, no skip at the empty-heap sentinel.
  --     Dot N = 3, v = -7, e = 5, s = 1: c = -21 → -11, r = 15 → 7 + 2, ub = -6 = 2·(-3).
  let mDot : MetricKind := .dot 3
  ok := ok && (← checkEq "metric_step_ok" (decide (StepOk mDot 1 (-7) 5 (some (-3)) ⟨-11, 9, false⟩)) true)
  ok := ok && (← checkEq "metric_tie_no_skip" (decide (StepOk mDot 1 (-7) 5 (some (-3)) ⟨-11, 9, true⟩)) false)
  ok := ok && (← checkEq "metric_radius_plus_one" (decide (StepOk mDot 1 (-7) 5 (some (-3)) ⟨-11, 8, false⟩)) false)
  ok := ok && (← checkEq "metric_floor_not_trunc" (decide (StepOk mDot 1 (-7) 5 (some (-3)) ⟨-10, 9, false⟩)) false)
  ok := ok && (← checkEq "metric_sentinel_no_skip" (decide (StepOk mDot 1 (-7) 5 none ⟨-11, 9, false⟩)) true)

  -- 15. Block check: a norm outside the bounds, a tie at the cutoff, a negative dot (bounded by
  --     the smallest norm).  Dot norms 2..5, d = 4: ub = 20 = 2·(12 - 2).
  let docs : List (Nat × Nat) := [(2, 9), (5, 7)]
  ok := ok && (← checkEq "block_tie_no_skip" (decide (BlockOk .dot 1 2 5 36 4 (some 12) docs false)) true)
  ok := ok && (← checkEq "block_skip" (decide (BlockOk .dot 1 2 5 36 4 (some 13) docs true)) true)
  ok := ok && (← checkEq "block_norm_outside" (decide (BlockOk .dot 1 2 4 36 4 (some 13) docs true)) false)
  ok := ok && (← checkEq "block_l2_m_too_large" (decide (BlockOk (.l2 3) 1 2 5 37 4 none docs false)) false)
  ok := ok && (← checkEq "block_negative_dot" (decide (BlockOk .dot 0 2 5 36 (-4) (some (-6)) docs false)) true)

  -- 15b. Hybrid block check: W = 3, C = 2, sMax = 5, d = 4 -> ub = 22 = 2·(13 - 2).
  let hScores : List Nat := [0, 5, 2]
  ok := ok && (← checkEq "hybrid_block_tie_no_skip" (decide (HybridBlockOk 3 2 1 5 4 (some 13) hScores false)) true)
  ok := ok && (← checkEq "hybrid_block_skip" (decide (HybridBlockOk 3 2 1 5 4 (some 14) hScores true)) true)
  ok := ok && (← checkEq "hybrid_block_smax_too_small" (decide (HybridBlockOk 3 2 1 4 4 (some 14) hScores true)) false)
  ok := ok && (← checkEq "hybrid_block_negative_dot" (decide (HybridBlockOk 3 2 0 0 (-4) (some (-9)) [0, 0] true)) true)

  -- 16. Cosine skip threshold: no cutoff, ordinary, clamped at the smallest `i64`.
  ok := ok && (← checkEq "cosine_no_cut" (lazyVThresh none 3) (-9223372036854775808))
  ok := ok && (← checkEq "cosine_thresh" (lazyVThresh (some 10) 4) 6)
  ok := ok && (← checkEq "cosine_clamped" (lazyVThresh (some 0) 9223372036854775809) (-9223372036854775808))

  -- 17. Wrapped scores: congruent and in range, not congruent, congruent but not an `i32`.
  ok := ok && (← checkEq "wrap_ok" (decide (WrapOk 2147483648 (-2147483648) (-1))) true)
  ok := ok && (← checkEq "wrap_not_congruent" (decide (WrapOk 2147483648 (-2147483647) (-1))) false)
  ok := ok && (← checkEq "wrap_out_of_range" (decide (WrapOk 5 4294967301 1)) false)

  -- 18. Whole search, shift 1. Keys 21, 21, 6 for ids 9, 4, 7: the smaller id wins the tie, with
  --     and without a refinement pass. A key outside an interval and a repeated id are refused.
  let sd := fun (id : Nat) (key v : Int) =>
    ({ doc := (id, key), floor := Int.fdiv key 2, first := ⟨v, 2⟩, second := ⟨v, 1⟩ } : SearchDoc)
  let sds := [sd 9 21 11, sd 4 21 10, sd 7 6 3]
  ok := ok && (← checkEq "search_ok" (decide (SearchOk 2 sds)) true)
  for limit in [0, 64] do
    let o := searchRun 1 limit sds
    ok := ok && (← checkEq "search_refined" o.refined (limit == 0))
    ok := ok && (← checkEq "search_top" (o.top.map Prod.fst) [4])
    ok := ok && (← checkEq "search_ties" (o.ties.map Prod.fst) [9])
    ok := ok && (← checkEq "search_classes" (o.winners, o.boundary) (0, 2))
  ok := ok && (← checkEq "search_key_outside" (decide (SearchOk 2 (sd 3 21 12 :: sds))) false)
  ok := ok && (← checkEq "search_negative_floor" (decide (SearchOk 2 [sd 3 (-7) (-5)])) true)
  ok := ok && (← checkEq "search_same_id" (decide (SearchOk 2 (sd 4 5 2 :: sds))) false)
  let oZero := searchRun 0 64 sds
  ok := ok && (← checkEq "search_k_zero_fields"
    (oZero.refined, oZero.tau, oZero.sigma, oZero.winners, oZero.boundary) (false, 0, 0, 0, 0))
  ok := ok && (← checkEq "search_k_zero_hits" (oZero.top.map Prod.fst, oZero.ties.map Prod.fst) ([], []))
  let oNil := searchRun 3 64 []
  ok := ok && (← checkEq "search_empty_fields"
    (oNil.refined, oNil.tau, oNil.sigma, oNil.winners, oNil.boundary) (false, 0, 0, 0, 0))
  ok := ok && (← checkEq "search_empty_hits" (oNil.top.map Prod.fst, oNil.ties.map Prod.fst) ([], []))

  -- 19. RRF, Calls, Delta, and Plan3 self-checks
  let rrfOut := checkRrfLine ["0", "60", "5", "2:10,20;1:20,10"]
  ok := ok && (← checkEq "rrf_self_check" (match rrfOut with | .ok s => s | .error e => e) "0\t10:185:3782,20:184:3782")
  let callsRec := recoverWhole ((encodeCalls [[1], [2, 3]]).take 2) []
  ok := ok && (← checkEq "calls_torn_drop" callsRec [1])
  let dMain := lookup (replay ([] : WalStore String String String) [.upsert "a" "v1" "p1"])
  let d1 := deltaBuild dMain Delta.empty [.upsert "b" "v2" "p2", .delete "a"]
  ok := ok && (← checkEq "delta_overlay_get" (d1.get dMain "a", d1.get dMain "b") (none, some ("v2", "p2")))
  let l3Out := checkLayersLine ["P3", "0", "4", "0,1:2", "1,3:3:1"]
  ok := ok && (← checkEq "layers_p3_self_check" (match l3Out with | .ok s => s | .error e => e) "0\tOK\t0,3\t1,2")

  if ok then
    IO.println "ultrafine-guard self-test: PASS"
    return 0
  else
    IO.eprintln "ultrafine-guard self-test: FAIL"
    return 1

private def printUsage : IO Unit := do
  IO.println "Usage: ultrafine-guard [--self-test] [--mode scores|topk|dot-blockwise|wal-replay|metric|block|hybrid-block|cosine-skip|wrap|search|sparse-layers|rrf|ttl|calls|dot-l2|streaming|delta|layers] [--k K] [--uniform] [--emit-scores]"

def main (args : List String) : IO UInt32 := do
  let mut selfTest := false
  let mut mode := "scores"
  let mut k : Nat := 10
  let mut uniform := false
  let mut emitScores := false
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--self-test" :: tl =>
        selfTest := true
        rest := tl
    | "--uniform" :: tl =>
        uniform := true
        rest := tl
    | "--emit-scores" :: tl =>
        emitScores := true
        rest := tl
    | "--mode" :: m :: tl =>
        mode := m
        rest := tl
    | "--k" :: ks :: tl =>
        match ks.toNat? with
        | some kv =>
            k := kv
            rest := tl
        | none =>
            IO.eprintln s!"invalid --k value: {ks}"
            return 1
    | "--help" :: _ =>
        printUsage
        return 0
    | "-h" :: _ =>
        printUsage
        return 0
    | flag :: _ =>
        IO.eprintln s!"unknown argument: {flag}"
        printUsage
        return 1
    | [] => break
  if selfTest then
    runSelfTest
  else if mode == "scores" then
    runScoresMode uniform
  else if mode == "topk" then
    runTopKMode k uniform
  else if mode == "dot-blockwise" then
    runDotBlockwiseMode uniform emitScores
  else if mode == "wal-replay" then
    runWalReplayMode
  else if mode == "metric" then
    runCheckMode checkMetricLine
  else if mode == "block" then
    runCheckMode checkBlockLine
  else if mode == "hybrid-block" then
    runCheckMode checkHybridBlockLine
  else if mode == "cosine-skip" then
    runCheckMode checkCosineSkipLine
  else if mode == "wrap" then
    runCheckMode checkWrapLine
  else if mode == "search" then
    runCheckMode checkSearchLine
  else if mode == "sparse-layers" then
    runSparseLayersMode k
  else if mode == "rrf" then
    runCheckMode checkRrfLine
  else if mode == "ttl" then
    runTtlMode
  else if mode == "calls" then
    runCallsMode
  else if mode == "dot-l2" then
    runCheckMode checkDotL2Line
  else if mode == "streaming" then
    runCheckMode checkStreamingLine
  else if mode == "delta" then
    runDeltaMode
  else if mode == "layers" then
    runCheckMode checkLayersLine
  else
    IO.eprintln s!"unknown mode: {mode}"
    printUsage
    return 1
