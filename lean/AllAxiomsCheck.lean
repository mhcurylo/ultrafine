import Lean
import Ultrafine
import Blur

/-!
Whole-environment zero-axiom audit.

Walks every constant declared in every loaded `Ultrafine` and `Blur` module (public and private,
theorems and definitions) and fails if any declaration is an `axiom`, `opaque`, `unsafe`,
`@[extern]`, `@[implemented_by]`, or depends on any axiom (`sorryAx`, `propext`, `Quot.sound`,
`Classical.choice`, `Lean.ofReduceBool`, etc.).

`xtask` checks the printed `MODULE <name>` list against all `.lean` files under `lean/Ultrafine/`
and `lean/Blur/` so no unimported file can escape the audit.
-/

open Lean Elab Command

/-- Lean's inductive elaborator auto-generates `<Ctor>.injEq` using `propext` for every
    constructor with arguments, and `<Ind>.ctorIdx` / `<Ind>.ctorIdx._impl` with
    `@[implemented_by]` + `unsafe` for every multi-constructor inductive. Because those names
    are already owned by the inductive/constructor, user code cannot declare them; we still
    verify that they never introduce `sorryAx` or other axioms. -/
private def isAutoCtorInjEq (env : Environment) : Name → Bool
  | .str p "injEq" =>
      match env.find? p with
      | some (.ctorInfo _) => true
      | _ => false
  | _ => false

private def isAutoCtorIdx (env : Environment) : Name → Bool
  | .str p "ctorIdx" =>
      match env.find? p with
      | some (.inductInfo _) => true
      | _ => false
  | .str (.str p "ctorIdx") "_impl" =>
      match env.find? p with
      | some (.inductInfo _) => true
      | _ => false
  | _ => false

#eval show CommandElabM Unit from do
  let env ← getEnv
  let modNames := env.header.moduleNames
  let mut localModIdxs : Array Nat := #[]
  let mut loadedMods : Array String := #[]
  for i in [:modNames.size] do
    let s := modNames[i]!.toString
    if s == "Ultrafine" || s.startsWith "Ultrafine." || s == "Blur" || s.startsWith "Blur." then
      localModIdxs := localModIdxs.push i
      loadedMods := loadedMods.push s
  for s in loadedMods do
    IO.println s!"MODULE {s}"
  let mut checked : Nat := 0
  let mut bad : Array String := #[]
  for i in localModIdxs do
    let md := env.header.moduleData[i]!
    for name in md.constNames do
      if let some info := env.find? name then
        match info with
        | .axiomInfo _ =>
            bad := bad.push s!"axiom declaration: {name}"
        | .opaqueInfo _ =>
            bad := bad.push s!"opaque declaration: {name}"
        | _ =>
            let autoIdx := isAutoCtorIdx env name
            if info.isUnsafe && !autoIdx then
              bad := bad.push s!"unsafe declaration: {name}"
            if isExtern env name then
              bad := bad.push s!"extern declaration: {name}"
            if (Compiler.getImplementedBy? env name).isSome && !autoIdx then
              bad := bad.push s!"implemented_by declaration: {name}"
            let axs ← Lean.collectAxioms name
            let allowed :=
              if isAutoCtorInjEq env name then
                axs.all (· == ``propext)
              else
                axs.isEmpty
            if !allowed then
              let axNames := axs.toList.map Name.toString
              bad := bad.push s!"{name} depends on axioms: {axNames}"
        checked := checked + 1
  if !bad.isEmpty then
    for msg in bad do
      IO.eprintln s!"AXIOM_AUDIT_ERROR: {msg}"
    throwError s!"whole-environment zero-axiom audit failed ({bad.size} violations)"
  IO.println s!"ALL_CLEAN {checked} {loadedMods.size}"
