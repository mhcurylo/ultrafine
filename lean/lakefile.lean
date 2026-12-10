import Lake
open Lake DSL

package ultrafine where
  version := v!"0.1.0"
  leanOptions := #[⟨`autoImplicit, false⟩]

@[default_target]
lean_lib Ultrafine where
  roots := #[`Ultrafine]

@[default_target]
lean_exe «ultrafine-guard» where
  root := `Main
