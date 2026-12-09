---
name: tenferro-compute
description: Write Rust programs that use tenferro for tensor computation, autodiff, einsum, linear algebra, and explicit backend execution.
---

# tenferro-compute

Load this skill when the task is to **use** tenferro from downstream Rust code,
not when changing tenferro itself.

## Fast path

1. Choose the API tier: direct concrete tensors, eager tensors, or traced
   graphs. The same operation has different receivers and arities at each tier.
2. Add the direct crates for that tier. There is no root `tenferro` facade;
   import operation families such as `tenferro-einsum` and `tenferro-linalg`
   directly.
3. Bring the family's operation trait into scope: `CoreOps` (from
   `tenferro-runtime`), `LinalgOps`, `EinsumOps` / `TensordotOps`, `FftOps` on
   concrete tensors; `TracedLinalgOps`, `TracedEinsumOps`, `TracedFftOps` on
   traced values; `EagerLinalgOps`, `EagerEinsumOps`, `EagerFftOps` on an
   `EagerSession`. An E0599 saying that a method does not exist usually means
   the right operation trait is missing. Every family follows one grammar:
   `x.op(…, exec)`, `x.op_with(…, &opts, exec)` (only for an operation with
   options) and, where declared, `x.op_into(…, &opts, exec, dest)` (no `&opts`
   for an operation without options, e.g. `a.solve_into(&b, exec, dest)`).
4. If an older example mentions a removed module/free function or a
   constructor signature that no longer compiles, read the [API migration
   guide](../../../docs/getting-started/api-migration.md).
5. Read only the relevant reference below before writing the program.

| Need | Read |
| --- | --- |
| Crates, features, CPU providers, scratch crates | [crate selection](references/crate-selection.md) |
| Call grammar, tier arities and operation-trait imports | [API cheatsheet](references/api-cheatsheet.md) |
| Per-call dispatch cost, batching, engine reuse and compile-once/run-many | [performance idioms](references/performance-idioms.md) |
| Column-major data, einsum syntax, registration, threading, copies and setup traps | [pitfalls](references/pitfalls.md) |

## Non-negotiable defaults

- **Column-major storage.** Dense buffers are column-major: the leftmost
  dimension varies fastest. Row-major data passed to `from_vec_col_major` is
  silently reinterpreted as column-major — permuted/wrong values, never
  rejected. Import row-major (C-order) buffers with `from_vec_row_major`.
- **No facade crate.** `cargo add tenferro` fails by design; depend on the
  crates you need (`tenferro-runtime`, `tenferro-cpu`, and operation crates).
- **Tensor linalg first; drop to the dense library only for what it lacks.**
  `tenferro-linalg` is the tensor-level surface: same engine, batching, and
  autodiff. A supported tensor operation stays there even when you do not want
  AD (`LinalgOps::cholesky` on a `TypedTensor` takes no AD and runs on the
  caller's engine, CUDA included); do not re-implement it. Call the dense library
  `colmat` (formerly `t4a-faer`; re-exported as `tenferro_cpu::faer`) directly for a matrix routine
  the tensor surface does not expose, on host column-major buffers (a
  CUDA-resident buffer cannot be borrowed as host data — download first), with
  your own scratch buffer and your own `Par`; read its [usage
  skill](https://github.com/tensor4all/faer/blob/main/skills/faer-usage/SKILL.md)
  before re-implementing a routine, and see [external linear algebra
  interop](../../../docs/guides/external-linalg-interop.md) for the storage and
  provider rules. The planned rename of the package to `colmat` is not in effect.
- **Explicit execution owner.** Every operation takes the engine the caller
  holds, as `&mut dyn Engine`:
  `let mut engine = CpuEngine::new(Pool::builder().threads(n).build()?);` then
  `a.matmul(&b, &mut engine)?`. An eager session borrows the same value
  (`ctx.with_eager_session(&mut engine, |s| ...)`), and every eager operation
  that needs the engine is a session method: `s.grad`, `s.vjp`, `s.jvp`,
  `s.backward(&loss)`, `s.detach(&x)`, `s.duplicate_value(&x)`. No eager tensor
  or runtime method takes an engine. There is no entry call and no
  reentry error: the borrow is the exclusion contract. Construct the engine and
  runtime once and reuse them — per-call construction discards the pool, the
  plan cache and the buffer pool.
- **One pooled engine per computation.** Build one pooled engine for the
  computation and pass `&mut engine` down; do not construct engines per call.
  `CpuEngine::serial()` is not a production default: it is for a job that
  already runs inside a pool you forked (one serial engine per task) or for
  tiny work. For a loop of independent items around tenferro calls, follow the
  [outer-loop decision guide](../../../docs/guides/cpu-execution.md#outer-loops-around-tenferro-calls).
  Name the pool and token through `tenferro_cpu::Pool` and
  `tenferro_cpu::threadteam`; do not add your own `threadteam` dependency.
- **No hand-built adjoints.** Write `A^H B`, `A B^H` and `D diag(c) D^H` with
  `DotGeneralOptions::lhs`/`rhs(Conj::Yes)` or `EinsumOptions::conj`, not a
  conjugate-transpose copy followed by `matmul`; see the [API
  cheatsheet](references/api-cheatsheet.md#conjugated-products).
- **Representation is not reuse.** Integer einsum labels still plan. For a
  repeated compatible equation/input count/dtype/shape, prepare a
  `ConcreteEinsumPlan` once, even from a string; see
  [performance idioms](references/performance-idioms.md). Do not flatten
  parenthesized contraction order into label arrays.
- **Einsum dialect.** Equations need the explicit arrow (`"ij,jk->ik"`).
  Flat notation supports one right-aligned, broadcastable `...` ellipsis per
  term; `EinsumNotation` provides the programmatic form.
- **Result-returning operators.** Traced operators return `Result`; propagate
  with `?`.
- **No `Clone` on tensors.** `Tensor` and the dynamic `TypedTensor` do not
  implement `Clone`; `duplicate()` returns an independent copy and fails for
  device-only storage. Share with `Arc<Tensor>` or views instead.
- CPU/GPU transfers are explicit; unsupported GPU operations do not silently
  fall back to CPU.
- Traced standard extensions need an explicitly installed extension module and
  a matching registered runtime engine.
- Keep a scratch crate in its own Cargo workspace (use an empty
  `[workspace]` table when it lives inside a checkout). The CPU crates declare
  no backend feature.

The executable Rust examples in the references are extracted from
`docs/tutorial-code/src/bin/tenferro_compute_skill.rs` and compiled by the
existing tutorial-binary test.
