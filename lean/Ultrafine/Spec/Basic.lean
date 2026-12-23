import Ultrafine.Guard.Dot
import Ultrafine.Guard.Sorted
import Ultrafine.Guard.TopK

/-!
# Spec: list vocabulary

Inductive predicates the headline theorems use to talk about positions and lengths in lists.
They replace `List.get?`, `List.Mem` and `List.length` equalities, whose core lemmas depend on
`propext`.

Pin conventions used in every `Spec/*.lean` file:

* An inductive is pinned by one `example` per constructor (its exact type) and one exhaustive
  `match` (no other constructor exists). Adding, removing or changing a constructor breaks the
  build here.
* A structure is pinned by its field types and its eta law (no other field exists).
* A definition is pinned by one `rfl` example per defining equation, written as in the source.
* A headline theorem restates the original's binders verbatim and is proved by applying it.
-/

namespace Ultrafine.Spec

/-! ## `AtIdx l n a`: `l[n] = a`

```
inductive AtIdx {α : Type} : List α → Nat → α → Prop
  | zero : AtIdx (x :: xs) 0 x
  | succ : AtIdx xs n y → AtIdx (x :: xs) (n + 1) y
```
-/

example {α : Type} {x : α} {xs : List α} : AtIdx (x :: xs) 0 x := AtIdx.zero
example {α : Type} {x y : α} {xs : List α} {n : Nat} (h : AtIdx xs n y) :
    AtIdx (x :: xs) (n + 1) y := AtIdx.succ h
example {α : Type} {l : List α} {n : Nat} {a : α} : AtIdx l n a → True
  | .zero => trivial
  | .succ _ => trivial

/-! ## `Mem a l`: `a` occurs in `l`

```
inductive Mem {α : Type} (a : α) : List α → Prop
  | head : Mem a (a :: xs)
  | tail : Mem a xs → Mem a (x :: xs)
```
-/

example {α : Type} {a : α} {xs : List α} : Mem a (a :: xs) := Mem.head
example {α : Type} {a x : α} {xs : List α} (h : Mem a xs) : Mem a (x :: xs) := Mem.tail h
example {α : Type} {a : α} {l : List α} : Mem a l → True
  | .head => trivial
  | .tail _ => trivial

/-! ## `SameLen as bs`: equal lengths

```
inductive SameLen {α β : Type} : List α → List β → Prop
  | nil  : SameLen [] []
  | cons : SameLen as bs → SameLen (a :: as) (b :: bs)
```
-/

example {α β : Type} : SameLen ([] : List α) ([] : List β) := SameLen.nil
example {α β : Type} {a : α} {b : β} {as : List α} {bs : List β} (h : SameLen as bs) :
    SameLen (a :: as) (b :: bs) := SameLen.cons h
example {α β : Type} {as : List α} {bs : List β} : SameLen as bs → True
  | .nil => trivial
  | .cons _ => trivial

/-! ## `SortedBy R l`: every element is `R`-related to all later ones -/

example {α : Type} (R : α → α → Prop) : SortedBy R [] = True := rfl
example {α : Type} (R : α → α → Prop) (x : α) (xs : List α) :
    SortedBy R (x :: xs) = ((∀ y, Mem y xs → R x y) ∧ SortedBy R xs) := rfl

/-- Two lists sorted by an asymmetric relation are equal when they have the same members. So
    sorting has one possible result, whatever the algorithm and the order of its input. -/
theorem sorted_unique {α : Type} {R : α → α → Prop} (asymm : ∀ a b, R a b → ¬ R b a)
    (L M : List α) (hL : SortedBy R L) (hM : SortedBy R M) (h : ∀ d, Mem d L ↔ Mem d M) : L = M :=
  sortedBy_ext asymm L M hL hM h

end Ultrafine.Spec
