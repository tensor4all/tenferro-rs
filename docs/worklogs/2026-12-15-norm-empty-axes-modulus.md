# `norm` over no axes returns the elementwise modulus (#2636 item 2)

## Decisions

- **The empty reduction is the elementwise norm, not a copy.** `norm(x, dim=[])`
  used to return the input copied — a negative entry survived as a negative
  "norm", and a complex input came back as `C64` while every other norm order
  answers in a real dtype. Owner decision (2026-12-15), option A of #2636:
  the reduction over no axes applies the norm formula to one entry at a time,
  which is `|x|`, with the shape unchanged and a complex input answered in its
  real dtype. Rejected: refusing `dim=[]` (option B, breaks a reachable call
  that already had a meaning) and keeping the copy (option C, keeps the negative
  and complex results). The contract is the owner's; no external library is
  quoted as the authority for it.
- **`ord = 0` over no axes follows the same rule** and returns `|x|`, not the
  nonzero indicator: with no axis reduced there is no count to take, and the
  decision named the elementwise modulus for the empty case. Pinned by a test so
  the choice is visible rather than incidental.
- **All three layers change together**, in their own empty-axes shortcut:
  `tensor_ext::norm_from_read` (`backend.abs_read`), the eager composite
  (`session.abs`), and the traced composite (`a.abs()`). Reading `abs` through
  the backend instead of `to_contiguous_read` is what keeps the operand where it
  lives, so a device tensor is normed on the device rather than staged.

## Verification conclusions and constraints

- Concrete, eager and traced surfaces agree on f64 and c64: value `|x|`, shape
  unchanged, `F64` for a complex input. The traced case is checked by executing
  the compiled graph, not only by its metadata; the recording test separately
  pins one elementwise op instead of a reduction.
- CPU only. The CUDA residency of the empty-axes path is source-inspected
  (`abs_read` is the `elementwise_unary` device kernel, which preserves shape and
  maps `C64` to `F64` without downloading the payload), not covered by a test:
  the existing `cuda_*` norm tests reduce over `[0]`, `[1]` or `[0, 1]`, so none
  of them reaches this branch.
- #2636 item 1 (the `matrix_norm` copy) and item 3 (`matrix_1/inf_norm`, split
  out as #3158) are untouched.
