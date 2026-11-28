# Eager AD Overhead: Per-Op Derivative Fragments, Copy and Cache-Key Rules

## Status

Accepted by the maintainer on 2026-11-29 and revised the same day after review. **Not implemented yet.** The
code at `cca34f7c` still does what the "Current behaviour" paragraphs say.

- Tracking issue: [#2793](https://github.com/tensor4all/tenferro-rs/issues/2793). Each work item is a separate
  issue, listed in [Delivery](#delivery).
- When an item lands, its PR updates this document and moves the item into an "Implemented mapping" section.
  This document must not describe as current something the code does not do yet.

Source: an audit of five reports from a Tenferro.jl developer:
[#2771](https://github.com/tensor4all/tenferro-rs/issues/2771),
[#2772](https://github.com/tensor4all/tenferro-rs/issues/2772),
[#2773](https://github.com/tensor4all/tenferro-rs/issues/2773),
[#2774](https://github.com/tensor4all/tenferro-rs/issues/2774) and
[#2775](https://github.com/tensor4all/tenferro-rs/issues/2775).
Each report was checked against `cca34f7c`, and every reproducer was rerun on an Apple M2. The absolute times
there are 2–4× lower than the reporter's i9-9900K. The ratios reproduce.

## Root causes

| # | Root cause | Reports |
|---|---|---|
| R1 | Values that are already owned, compact and immutable are copied **by contract**. `to_contiguous_read` always copies. Eager structural ops, including `broadcast_in_dim`, duplicate their source before taking a view. `AdValueRecord` and `RetainedValue` each own an `AllocationGroup`, so they cannot share storage. | #2771, #2774, #2775 |
| R2 | Cache keys are computed **after** the work they cache. `prepare` lowers and resolves before its lookup. Eager backward replays the whole journal before its prepared-derivative lookup. | #2772, #2774 |
| R3 | Eager backward and eager JVP pay a fixed per-call cost on top of their kernels (details below). | #2774, #2775 |
| R4 | strided-basic's one- and three-operand inner loops have **no stride-0 fast path**. | #2773 |

**Current behaviour behind R3.** The VJP driver `semantic_eager_vjp_many` replays the journal into a semantic
program and keys its prepared-derivative cache on that program's fingerprint.

- **On a hit**, it skips both the AD transform and `compile`/`prepare`. It still pays for:
  - the replay;
  - the leaf, residual and seed copies;
  - building result handles;
  - the prepared run.
- **On a miss**, it transforms, compiles and prepares.
- The ~4.6 µs/op in #2774 is the slope of the whole backward per recorded op. It is not the cost of the replay
  alone.
- The prepared run plans fusion of elementwise regions at `prepare` time (`plan_elementwise_regions` in
  `runtime/preparation.rs`). On CPU a chain like `add → mul → exp → tanh` over 16,384 elements executes as one
  fused command; `runtime_public_api.rs`, `prepared_elementwise_region_executes_as_one_fused_command`, asserts
  `elementwise_region_execution_counts() == (1, 0)`.

So the compiled backward can gain from fusion on large elementwise chains. The replacement in D3 must be measured
against it.

## Decisions

### D1. Copy only to meet a layout requirement

- A value is copied only when a consumer needs a layout the value does not have. Belonging to a particular API
  layer is never a reason to copy.
- Sharing happens at the retention level. [#1938 D2](tensor-session-redesign-1938.md) already forbids copying
  elements to promote an owner into retention, and says an ordinary host tensor carries no `Arc`. The fix
  enforces that decision; it does not change it:
  - one retention container, shared by `Arc` among the eager value, the AD record and residuals;
  - an eager value is that container plus a layout;
  - `transpose`, compatible `reshape`, `slice` and `broadcast_in_dim` create layouts, not copies.
- A boundary that needs a compact owner copies once and explicitly: `into_value` on a shared value returns
  `NotUnique`, and FFI hand-off copies.
- **`backward()` is accumulate-only.** It accumulates into leaf gradients and moves the first gradient of a leaf
  into its slot instead of copying it. Returning a gradient bundle as well needs storage shared with the leaf
  slot (D1 sharing); it is never a second copy.
- **Checked engine fact.** CPU `dot_general` already consumes transposed, permuted and conjugated views without a
  copy:
  - fused permutations go to faer with swapped strides;
  - non-fusable ones go to tcontract's packed driver;
  - conjugation goes through the conj flags.

  On aarch64 the strided routes are slower than compact operands. That is measured per route upstream in
  tensor4all/tcontract-rs#228.

### D2. A cache key must be computable without doing the cached work

- Key program caches on inputs known before the cached work runs:
  - semantic fingerprint;
  - options;
  - runtime identity and epoch;
  - targets;
  - input signature.
- Confirm a fingerprint match with the existing exact structural equality.
- **`Runtime::prepare`.** First measure how much of #2772 a single lookup before lowering removes. The shared
  value is the execution plan (`PreparedProgram`). A re-traced call that hits gets a `Prepared` assembled with its
  own bindings. Lowering is memoized and the root digest computed once only if the measurement shows they still
  matter.
- **Signature comparison** in `Runtime::run` without rebuilding the signature compares every field the
  signature's equality compares: dtype, shape, placement, layout class, strides, alignment, backend family and
  allocation domain.
- **Deferred:** hash-consed identity at node construction. It is the general form of this rule but is not needed
  by any current item.

### D3. Eager derivatives run per recorded op, as cached prepared fragments

**Target.** Eager backward and eager JVP no longer replay the whole journal into one program per call. Instead,
the derivative of **each recorded op** is a small program: its **fragment**. Each fragment is built once,
compiled and prepared **with the runtime's elementwise fusion**, cached, and run per call.

The traced/jit path (`AdContext::vjp` / `vjp_many` / `jvp`, `GraphCompiler`, `Runtime::prepare`) is unchanged.

**Why fragments rather than direct execution.**
- Rules for decompositions derive their VJP by **linearize-then-transpose**. For example, `LinalgOp::Svd` goes
  through `SemanticLinearFragmentBuilder` in `tenferro-linalg/src/ad/semantic.rs`. Such a rule emits a long chain
  of small elementwise ops: coefficient matrices such as `1/(s_j² − s_i²)`, masks, scalings, conjugations.
- Today `prepare` fuses those chains (`plan_elementwise_regions`). Executing each emitted op directly on concrete
  values would launch every one of them as a separate kernel and lose that fusion.
- **Losing fusion inside a rule's expansion is not acceptable.** A fragment keeps it.

**What a fragment removes from today's per-call cost.**
- **The whole-tape replay.** A fragment's cache key is computable before any work (D2):
  - the op and its attributes, including the extension op identity;
  - the input, output and residual metadata recorded on the journal node;
  - the active-input mask;
  - the runtime epoch and the target.
- **The leaf, residual and seed copies.** A fragment's inputs are borrowed `TensorRead`s of the retained values
  (D1).
- **A new prepare for every new graph shape.** A training step reuses the same small set of fragments across
  steps, even when the step's graph differs from the previous one.

**One rule set.** Rules emit through an `AdEmitter` trait instead of `&mut SemanticProgramBuilder`.
- `GraphEmitter` (today's builder) builds both traced derivatives and eager fragments.
- The trait covers what core rules use today: `add_op`, `value_metadata`, resolved extents, shape-payload
  translation. It also has an **entry for extension ops**. Extension rules emit extension operations, not only
  `CoreSemanticOp`; for example, the LU solve rules emit `LinalgOp::LuSolvePrepared`. Fragments run those through
  the extension's **registered session executor**.
- The public extension rule traits change. That is a breaking change, which is accepted.

**Direct execution, as an optimization only.** Once built, a fragment that contains **at most one kernel op**
(e.g. `Add`, `Neg`, a single `dot_general`) has nothing to fuse. It may run directly on the session, skipping the
prepared run. Structural ops run as views (D1).
- This choice is made per fragment from the fragment's content and cached with it. It is not a cost-model
  switch.
- A fragment with two or more fusible ops always runs prepared.

**Traversal** (D6).
- Walk the journal in reverse for VJP, or forward for JVP, restricted to the nodes that matter.
- Run each node's fragment, merge fan-in cotangents, and free each one after its last consumer.
- **Seeds.** The seed is the caller's cotangent, of the output's shape (`vjp`, `backward_with`). Only the implicit
  unit seed of a scalar output is a rank-0 value.

**Fusion across recorded ops.** Fusion inside a fragment is kept. Fusion **across** neighbouring recorded ops,
such as the backward of a user-written `tanh(exp(x*x + c))`, is not, unless such a chain is grouped into one
fragment.
- The grouping unit is a maximal run of recorded elementwise ops with single consumers, keyed by the run's op
  sequence and metadata.
- It is added only if gate case 3 below shows that it matters.

**Prerequisites.**
- **Complete residual masks**, for VJP and for JVP, core and extension rules alike. A fragment cannot recompute an
  undeclared value.
  - `Rem` declares no residuals.
  - `exp` and `tanh` save only their output for eager VJP, while their JVP rebuilds the coefficient from the
    input. Their JVP should use the saved output: `y·dx` for `exp`, `(1 − y²)·dx` for `tanh`.
- **Concrete output metadata** recorded on each journal node.
- **Inactive inputs.** Rules emit nothing for an input that does not need a gradient. Dead-code elimination would
  remove it from a fragment anyway, but only after the fragment has been built.

**Higher-order AD.**
- Composable derivatives are the functional `grad` / `vjp` / `jvp`. While grad mode is enabled they return
  tracked results: each fragment run is recorded in the journal as one node, whose own derivative is its
  fragment's derivative.
- `backward()` never records (D1).
- There is no `create_graph` option. `Gradients` holds numeric storage, and a recorded history would need a public
  return type to be usable from.

**Gate for retiring the replay path.** The replay path stays until the fragment path is measured against the
**current warm VJP**: prepared-derivative cache hit, same inputs, same thread counts (1 and the pool size), on:

1. `backward` of `sum(x + c)` on `[2,2]`;
2. the #2774 MLP shape;
3. the derivative of a large elementwise chain, e.g. `sum(tanh(exp(x*x + c)))` on `[1<<20]`, f32;
4. the VJP of `svd` (linearize-then-transpose) on a `[64,64]` and a `[512,512]` f64 matrix.

For cases 3 and 4, record `elementwise_region_execution_counts()` for both paths. The fragment path must fuse at
least what the current path fuses inside each rule.

The fragment path replaces the replay path for eager VJP only if:
- it is faster on case 1;
- it is no slower on cases 2–4, within noise;
- the numbers are recorded in the PR.

If case 3 loses, add the elementwise-run grouping above before retiring the replay path.

**Supersedes, once the gate passes.** [traced-over-trace-context.md](traced-over-trace-context.md) D2 / §3.8 for
derivative execution: there is no whole-journal replay per backward. The journal and its `Send + Sync` property
stay. It also supersedes the eager-VJP route in
[execution-engine-provider-architecture.md](execution-engine-provider-architecture.md).

**GPU.** Measure the same cases on a CUDA host when one is available. On GPU, fragments amortize launches through
fusion the same way prepared programs do.

### D4. Stride-0 operands are fixed in strided-basic

- In `inner_loop_map1` / `inner_loop_map3`, a stride-0 operand's **load** moves out of the loop, as
  `inner_loop_map2` already does. The element function is still called once per element: `map_into` takes an
  `Fn + Sync`, which is not a purity guarantee.
- A `fill` is used only on a path known to be a plain copy.
- tenferro-rs then bumps the strided family.
- The `select` VJP keeps its broadcast constant zero.
  - Rejected: `cotangent * convert(condition)`. It would leak NaN/Inf from the branch that was not selected.
  - Rejected: a compact zero. It would add a full-size allocation and fill to every call.
- **Deferred:** tile-based execution in strided-basic (#2752, tensor4all/strided-rs#526).

### D5. Acceptance counts the removed work at its source

- Each item is accepted against a counter placed where the removed work happens. A global allocator is not used:
  it also counts outputs the operation needs, and it misses copies into pooled buffers. Examples:
  - input-materialization calls and bytes;
  - LU factorizations;
  - derivative-program compiles and `prepare` calls;
  - lowering calls on a prepare hit;
  - kernel calls for the side of a cotangent that is discarded.
- Timings are reported in the PR as before/after numbers on representative cases. Tests do not assert them.

### D6. The AD traversal becomes a separable module, then moves to tidu-rs

The part worth separating is the one that decides **in which order the graph is differentiated and which
gradients are computed and added**. It is not the rules or the runtime.

| Owner | Responsibilities |
|---|---|
| AD traversal: first a tenferro-ad module, later tidu | JVP forward walk and VJP reverse walk; activity from the requested inputs; the difference between an absent gradient and a numeric zero; merging fan-in cotangents. The addition itself is a callback supplied by the caller. |
| tenferro-ad and the op families | The derivative formulas (`mul`, `solve`, FFT, …); which primal values are saved; shape, dtype and complex-conjugation semantics; extension registration; recording the eager journal. |
| tenferro runtime and backends | Retained storage and views, buffer lifetimes, execution on a session, fusion, `prepare` and its caches. |

**Steps.**
1. Build the boundary as a module inside tenferro-ad, as part of the `AdEmitter` work.
2. Have eager and traced both call the same traversal directly. Each passes its own value IDs. No common graph is
   built at each conversion.
3. Only after both use it, move the module to tidu-rs.

**Independence test.** A scalar example with no tenferro dependency shows:
- the two contributions of `x * x` are added;
- an input that is not connected gets an absent gradient;
- an arbitrary seed is preserved.

**Not built:** a compatibility layer for the old tidu API, a separate rule registry, or a new cache.

**History.** #1695 proposed the same extraction. It was folded into #974 and deferred, and the old tidu-rs is
archived (tensor4all/tidu-rs#48). The reason to revisit it now is concrete: eager and traced will execute the same
rules in two ways, which tests the traversal boundary in practice. Reactivating tidu-rs is a maintainer decision.

## Delivery

| Item | Issue | Depends on |
|---|---|---|
| Tracked op reads its inputs in place | #2778 | — |
| Shared retained storage (leaves, structural views incl. `broadcast_in_dim`, untracked inputs) | #2779 | — |
| Cheaper tracked-result recording; journal-reachable leaf lookup | #2780 | #2778; after #2779 if concurrent |
| `backward()` accumulate-only, first gradient moved | #2781 | — |
| Complete residual masks and journal metadata (VJP and JVP) | #2782 | — |
| No cotangent work for inactive inputs | #2783 | — |
| `AdEmitter` (core and extension ops) and the traversal module | #2784 | — |
| Eager backward through cached per-op fragments, gated on measurement | #2785 | #2782, #2783, #2784 |
| Eager JVP through cached per-op fragments | #2786 | #2784, #2785 |
| Exact equality on prepared-derivative fingerprint hits | #2787 | low priority while the replay path is being retired |
| Prepared-plan lookup before lowering | #2788 | — |
| `vjp_many` placeholder seed keeps its key | #2789 | — |
| Reshape at last use moves the buffer | #2790 | — |
| `Runtime::run` signature check without rebuilding | #2791 | — |
| strided-basic stride-0 load hoisting | tensor4all/strided-rs#533 | — |
| Bump strided, close #2773 | #2792 | strided-rs#533 |
| tcontract strided routes on aarch64, per route | tensor4all/tcontract-rs#228 | — |
| Move the traversal module to tidu-rs | #2795 | #2784, #2785, maintainer reactivating tidu-rs |
