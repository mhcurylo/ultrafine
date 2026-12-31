import Lake
open Lake DSL

package ultrafine where
  version := v!"0.5.2"
  leanOptions := #[⟨`autoImplicit, false⟩]

@[default_target]
lean_lib Ultrafine where
  roots := #[`Ultrafine]

/-- `blurLt`, the order of finite resolution that the project started from. No engine proof
    imports it. -/
@[default_target]
lean_lib Blur where
  roots := #[`Blur]

@[default_target]
lean_exe «ultrafine-guard» where
  root := `Main
