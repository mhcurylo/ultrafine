import Lake
open Lake DSL

package ultrafine where
  version := v!"0.4.0"
  leanOptions := #[⟨`autoImplicit, false⟩]

@[default_target]
lean_lib Ultrafine where
  roots := #[`Ultrafine]

/-- The `blurLt` toy model; not part of the engine proofs. -/
@[default_target]
lean_lib Blur where
  roots := #[`Blur]

@[default_target]
lean_exe «ultrafine-guard» where
  root := `Main
