# Sub-programs

Status: in progress under [#2691](https://github.com/tensor4all/tenferro-rs/issues/2691).
The approved step-1 design is the
[design comment on #2691](https://github.com/tensor4all/tenferro-rs/issues/2691#issuecomment-7072688632).
This document keeps the decisions that later work must follow and is updated by
each PR of the sequence.

A sub-program is a semantic program that an operation carries: a `scan` or
`cond` body, or the linear operator a Krylov solver applies. It is recorded
once and specialized for each concrete shape it is prepared at.

## What exists

| Piece | Where | Since |
|---|---|---|
| `Subprogram`: closed, shape-generic program | `tenferro_runtime::program::Subprogram` | step 1 (PR 1) |
| `TraceContext::record` and `RecordedProgram` | `tenferro_runtime` | step 1 (PR 1) |
| v2 semantic identity with sub-program calls | `program/identity.rs` | step 1 (PR 1) |
| Attaching calls (traced) and validating them | `SemanticProgramBuilder` / `TraceContext::add_extension_with_subprograms` | step 1 (PR 2) |
| Preparing callees with the outer program | `runtime/machinery/preparation.rs` | step 1 (PR 2) |
| Running a callee from an extension command (CPU) | `ExtensionExecutionContext::run_subprogram_into`, `execute_with_subprograms` | step 1 (PR 2) |
| AD through sub-programs | `tenferro_ad::semantic_extension::SubprogramAd`, `SemanticAdProgram::into_subprogram`, `Subprogram::close`, `SemanticProgramBuilder::inline` | step 1 (PR 3) |
| `scan`, `cond`/`switch`, `while_loop` | — | PRs 4–6 |

## Representation

- A `Subprogram` is an `Arc<SemanticProgram>` plus a **parameter count**. Its
  inputs are the declared parameters, in declaration order, followed by the
  **captures**. It has no `ProgramBindings`.
- **Captures are hoisted.** A tensor that the recorded closure binds from data
  (`from_vec_col_major`, `from_tensor_concrete_shape`) becomes a trailing input, and the tensor itself travels beside the program in
  `RecordedProgram::captures`. An operation that carries the sub-program
  receives captures as ordinary operands. Because of this, the identity never
  depends on tensor data: re-recording a closure over different weights of the
  same shape produces an equal `Subprogram`. Values from constant constructors
  (`full`, `zeros`, `ones`, `scalar`) are `Constant` ops: they stay in the
  program and are part of its identity, whatever their broadcast width, so
  recordings that differ only in such a value are different sub-programs. A
  test pins this contract.
- **Frozen at record time:** the operation list, value metadata with symbolic
  extents, shape guards and the cached fingerprint. **Not frozen:** concrete
  extents, engine placement, kernels and fusion, which are decided when the
  sub-program is prepared.
- `TraceContext::record(inputs, f)` traces `f` once on a fresh context whose
  parameters have symbolic extents (`concrete_shape()` fails inside `f`). Every
  declared parameter stays an input even if unused. A value of another trace
  context cannot enter the recording: combining it fails with the existing
  cross-context error, and returning it fails with `InvalidArgument`
  (`outputs`). An output that depends on a placeholder input `f` added itself
  fails with `InvalidArgument` (`f`), because that input would be neither a
  parameter nor a capture. A placeholder no output uses is pruned.
- `Subprogram::close(FrozenProgram)` closes any frozen program, such as a
  derivative program. Its unbound inputs become the parameters in program
  order, used or not. Bound inputs move behind them as captures, and extents
  that name inputs by position are renumbered.

## Calls and identity

- A `SemanticOperation` carries `subprograms: Box<[SubprogramCall]>`, which is
  empty for an operation without calls. A call is the callee, `input_meta` (the
  callee's inputs stated in the carrying operation's **operation-local**
  symbols) and `output_meta`, which follows from the other two and is therefore
  not part of the identity. In those symbols, `InputDim { input_idx }` names
  that operation's own input, the same convention that operation payloads use.
  Snapshots and imports renumber program inputs but never an operation's own
  inputs, so they copy calls unchanged.
- Sub-programs live on the operation, not in `ExtensionOp` payloads. The runtime
  owns their identity, validation and preparation, and extension authors never
  hash a program.
- The fingerprint tag is `tenferro.semantic-program.v2`. After an operation's
  placement, the encoder appends the call count and, for each call, the callee's
  cached 16-byte **sub-program** fingerprint and the encoded `input_meta`.
  `Subprogram::semantic_fingerprint` combines the program fingerprint with the
  parameter split, so it covers exactly what `Subprogram` equality compares.
  `SemanticProgram::semantic_fingerprint` of the same program ignores the split.
  Hashing therefore costs O(calls) per operation however deeply calls nest.
  Fingerprints are process-local cache keys (`DefaultHasher` is not stable
  across toolchains), and nothing persists them, so no v1 compatibility is
  needed.
- Exact equality compares calls pairwise. The callee comparison tries
  `Arc::ptr_eq` first and falls back to `semantic_eq`; the parameter counts and
  `input_meta` are compared as well. A snapshot copies calls only onto the one
  operation its replay appends, and it refuses a replay that appends anything
  else rather than guessing the owner. Recursion terminates because a callee is
  frozen before the operation that contains it.
- `Subprogram: Eq + Hash` uses the same structural definition, so two
  recordings of one closure are equal and caches keyed by a sub-program hit
  across recordings. The parameter split is part of the identity: the same
  program with one input treated as a capture instead of a parameter is a
  different sub-program.
- Retained-byte accounting charges a call's `input_meta` **and its callee**.
  A shared callee is counted at every call, which over-estimates sharing but
  never under-counts what a program keeps alive.
- Import checks the calls of an extension operation against its operands in the
  destination program, with the same code as the builder entry.

## Attaching calls

- An extension opts in with `ExtensionOp::subprogram_count` and states what each
  callee receives in `infer_subprogram_inputs`. `infer_output_meta` reads the
  callees' results with `ExtensionShapeContext::subprogram_outputs`.
- `input_count` counts the operation's own operands. The captures of each callee
  follow them, in the order of the calls; `TraceContext` appends them.
- A callee's parameters take the dtypes and shapes the operation states; its
  captures take those of the capture operands. Its shape guards become guards of
  the carrying operation.
- Callees must be free of effects and have outputs whose extents are determined
  by their inputs.
- Calls are **traced only**: the eager entries take an operation without a
  program to carry a sub-program, and refuse a payload that needs one.

## Preparation

- Callees are prepared **before** the outer cache producer, one after another,
  so the guard against nested preparation is unchanged.
- They are prepared for the extents the operands have under the outer signature,
  with the engine of the carrying operation. The outer plan keeps them and is
  charged for them in the cache.
- **Limit:** a program that has calls is specialized on the rank and **every
  concrete extent of all its inputs**. This is coarser than needed: two sizes
  that could share a plan, because no callee depends on the extent that differs,
  get one plan each. Programs without calls are specialized as before.
- Only a host engine is accepted, and an executor must answer
  `PreparedOperationExecutor::supports_subprograms`.

## Execution

- An extension supplies `execute_with_subprograms` to
  `define_extension_runtime!`. Its context is
  `ExtensionExecutionContext<dyn ExecutionEngine>`, with `subprogram_count`,
  `run_subprogram_into` and `run_subprogram`.
- A call runs the callee's schedule on the **same engine** and the **same
  extension cache store** as the command that calls it. No engine set is built
  from the caller's engines, no session is opened and no engine is created, so
  `REPOSITORY_RULES.md`, "Execution Engine Entry", is unaffected. The store is
  moved to the nested run and back, also when the callee fails or panics. A
  panic marks the engine broken, as for any extension command.
- The engine must complete each launch inline (`completes_launches_inline`).
- Inputs are all inputs of the callee, parameters then captures, as compact
  column-major host tensors of the prepared dtypes and shapes.
- Each output is copied once, from a pooled buffer, into the caller's
  destination. Writing into the destination from the producing kernel can be
  added without changing the interface.
- The operation's own outputs are checked like those of any extension.
  Preparation keeps each callee's output metadata at the prepared extents, and
  the check passes it, with the own operands only (not the captures), to
  `infer_output_meta`.

## Differentiation

- The transforms do not enter a callee on their own. The extension's rule
  decides what the derivative of the operation is and builds it from derivatives
  of the callee.
- Every rule request has `subprograms()` and `subprogram_ad()`. `SubprogramAd`
  holds the rule set of the enclosing transform and, inside an `AdContext` or an
  eager runtime, its transform cache. The free functions `semantic_jvp` and
  `semantic_vjp` have no cache, and neither has a `SubprogramAd` under them.
- The ordered inputs of a request (primals, tangents, activity, the returned
  cotangents) cover **all operands of the operation**: its own, then the captures
  of its calls. A capture can therefore be active.
- `SubprogramAd::jvp` and `vjp` return a program over the callee's inputs
  followed by the active seeds. A rule applies it once with
  `into_subprogram` and `SemanticProgramBuilder::inline`, or attaches it to an
  operation it emits. Higher orders need nothing more, because an emitted
  operation carries its callee and is differentiated by the same rule.
- An operation whose callee is the adjoint of a linear operator needs the
  cotangent first. The rule builds that program with a fresh builder, `inline`
  and `Subprogram::close`, as the fixture does.
- Options that make absent derivatives explicit zeros, or return the primal
  outputs with the tangents, come with `scan`, their first user.

The fixture is a solve of `(I - A(theta)) x = b`:

- JVP: `(I - A) dx = db + dA x`. The term `db` belongs to it whenever `b` is an
  operand.
- VJP: `(I - A^H) l = ct_x`, then `ct_b = l`, and `ct_theta` is the pullback of
  `theta -> A(theta) x` at the solution with cotangent `l`.

`crates/tenferro-ad/tests/integration/subprogram_ad.rs` checks both, and the
second order, for real and complex operators.

## What rejects an operation with calls

No path may run such an operation without its calls, so each of these returns a
typed error and has a test: an executor without sub-program support, an engine
that does not take host tensors, immediate (eager) and destination preparation,
recording an eager extension, XLA lowering, and arity mismatches at every entry
that takes no sub-programs. An eager derivative whose rule emits such an
operation stops at the last of these.
Fusion does not splice the elementwise body of such an operation.
