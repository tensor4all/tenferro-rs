# Eager AD Overhead: Per-Rule Derivative Graphs, Copy and Cache-Key Rules

## Status

Accepted by the maintainer on 2026-11-29 and revised the same day after review. D3 was replaced the same day:
the two-tier design (a structural-hash whole-backward cache and fused per-op fragments) gave way to per-node
execution of derivative graphs that are derived and optimized once per rule variant. The "Current behaviour"
paragraphs describe the baseline at `cca34f7c`; see D3 for the implemented path and remaining performance gates.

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
- **`Runtime::prepare` (required, not gated on measurement; #2788).** `CompiledGraph` holds only the frozen
  semantic program (`compile_frozen_program` freezes it and checks shape guards). Lowering and optimization
  happen only inside `prepare`, and `prepare_for_with_compiler_options` runs them **before** its cache lookup,
  because the key is derived from the lowered context. Profile of a cache hit for the SVD(u,s,vh) VJP (58
  instructions, Apple M2, `78404074`): about 340 µs per hit, of which `stage_semantic_program` (lowering,
  `optimize_exec_program`, `run_dot_passes`) is about 64%, dispatch resolution about 8%, and
  `compact_digest_half` plus `SemanticIdentity::exact_eq` about 16%. The fix:
  1. lower and optimize once per (semantic program, compiler options) and keep the result on the
     `CompiledGraph` / `FrozenProgram`;
  2. look up the prepared-plan cache before lowering, keyed on the inputs listed above;
  3. compute the root digest once, when the root identity is built, and drop the discarded schedule;
  4. make a hit on the **same** `CompiledGraph` O(1): the graph keeps the `Prepared` roots it produced in a
     small slot keyed by runtime identity, epoch, targets and input signature. Pointer identity of the frozen
     program replaces the fingerprint lookup and `exact_eq`, and the signature is compared in place without
     building an `InputSignature` (#2791). A structurally identical re-traced graph still takes the
     fingerprint lookup and one `exact_eq`;
  5. on a hit, reuse the specialization the first prepare settled on, so the redirect loop does not rerun.

  The shared value is the execution plan (`PreparedProgram`). A re-traced call that hits gets a `Prepared`
  assembled with its own bindings.
- **Signature comparison** in `Runtime::run` without rebuilding the signature compares every field the
  signature's equality compares: dtype, shape, placement, layout class, strides, alignment, backend family and
  allocation domain.
- **Deferred:** hash-consed identity at node construction. It is the general form of this rule but is not needed
  by any current item.

### D3. Eager derivatives execute per-node derivative graphs, derived and optimized once per rule variant

**Target.** Eager backward and eager JVP stop replaying the whole journal into a semantic program, transforming
it and preparing it on every call. The per-node path keeps no derivative cache keyed by graph structure or by
shape. The whole-journal fallback (`semantic_eager_vjp_many`, reached by `EagerSession::vjp` and by
`backward_from_seed` when `backward_by_variants` is `Unsupported`) **keeps** its prepared-derivative cache
(`PreparedDerivativeCache` in `tenferro-ad/src/eager.rs`). A hit on the 128-bit semantic fingerprint is confirmed
with `semantic_eq` against the replayed program stored in the entry; a mismatch is a miss that recomputes and
replaces the entry (#2787, #2899). The traced/jit path (`AdContext::vjp` / `vjp_many` / `jvp`, `GraphCompiler`,
`Runtime::prepare`) is unchanged.

**Why not cache whole derivative programs.** Measured on an Apple M2 (serial, release, `78404074`; harness in
PR #2802):

| | SVD(u,s,vh) VJP | `sum(tanh(exp(x*x)))` VJP |
|---|---|---|
| AD transform (linearize → transpose), symbolic shapes | 390 µs | 36 µs |
| `prepare`, new shape or cache hit (see D2) | 340–380 µs | about 52 µs |
| `run` | 60 µs at 8×8, 640 µs at 64×64 | 10 µs at 8×8 |
| Semantic ops before lowering / prepared commands | 69 / 58 (includes the forward `svd` and sums) | 13 / 13 |
| A `Prepared` made at 8×8, run at another shape | rejected (`prepared specialization projection mismatch`) | runs, bit-identical to a fresh prepare |

- The CPU provider specializes elementwise, reduction and layout kernels on dtype and rank only, but
  `dot_general` and indexing ops on every extent (`minimum_input_requirements` in
  `tenferro-cpu/src/runtime_adapter.rs`, renamed from `minimum_specialization_requirements` in #3312). A derivative program that contains a contraction needs a `Prepared`
  per shape.
- Lowering and optimization (`stage_semantic_program`) work on symbolic shapes, so an optimized derivative graph
  does not depend on extents, only on rank.

**Rule variants.** The unit of reuse is one rule applied to one kind of node, the **variant**:
op identity and attributes (including the extension op identity), dtype, rank, and which inputs and outputs are
active. Everything in the variant key is known from the node itself when it is recorded. Shapes and the
surrounding graph are not part of it.

**Derived once, kept per variant.** On the first use of a variant in a process:
1. build the single-node program with symbolic extents of that rank;
2. derive its JVP (`linearize`) or VJP (linearize, then transpose) with the existing rules;
3. lower and optimize it with the existing `stage_semantic_program`;
4. keep both the derived semantic graph (for higher-order AD) and the optimized program (for execution) in the
   rule's table.

**Each op carries its own table; nodes hold a reference.** The table belongs to the op's rule: one slot per
variant, holding the optimized `linear` (JVP) and `linear` + transpose (VJP) programs. Recording a node computes
its variant from data it already has and stores a reference to that slot in the node; the slot is filled on the
first use of the variant. Backward and JVP follow the reference and perform **no lookup**. Ops whose attributes
are not a small finite set (einsum subscripts, axis lists) index a small per-op map at record time instead of a
slot array; that map also has load-only reads. Structural ops (`transpose`, `reshape`, `slice`,
`broadcast_in_dim`) need no table: their derivatives are views.

The table is bounded by the number of variants a program uses, never grows with shapes
or graph size, is cleared by the existing cache-clear calls and counted in `cache_stats`. **The read path writes
no shared memory**: no lock and no reference-count increment. Measured lookup costs (M2, release, 1,200
entries):

| Structure | 1 thread | 8 threads, same entry |
|---|---|---|
| `HashMap` with SipHash | 23 ns | — |
| `HashMap` with an Fx-style hash | 3.4 ns | — |
| Fx `HashMap` behind `RwLock`, `Arc` clone | 12.8 ns | **1,664 ns** |
| Fx `HashMap` behind `Mutex`, `Arc` clone | 9.7 ns | 280 ns |
| Per-rule slots indexed directly (`OnceLock`), `Arc` clone | 3.9 ns | 334 ns |
| Per-rule slots indexed directly (`OnceLock`), borrowed | 1.0 ns | 3.1 ns |

Every row that slows down under contention writes to one shared cache line on each lookup: the lock word, or the
`Arc` reference count. Eight cores writing the same line move it between cores on every access, and the
`RwLock`'s compare-and-swap loop retries on top of that. A read that only loads keeps the line shared in every
core's cache. So the table is a per-rule slot array (or another structure with load-only reads), lookups return a
borrow, and only the first use of a variant takes a lock. Entries are immutable; clearing retires the table
generation and frees it when the runtime drops or when no session holds the old generation. The lookup happens
once per recorded node, at record time (above); the cheapest single-node execution is a direct kernel call of
about 0.6 µs.

**Hand-written graphs are an optimization hook.** The mechanism is built with the per-variant table (#2797): a rule
may supply its own `linear` (JVP) and `transpose` (VJP) graphs
through `AdEmitter` (#2784) for a variant where the derived, optimized graph is measurably slower. `svd` is the
first candidate (#2797): compare its derived graph (58 prepared commands including the forward) with a
hand-written one before adding it. Every hand-written graph is tested, with fixed seeds and small shapes:
- its JVP and VJP equal the derived ones, within a documented ULP bound;
- transpose consistency: `⟨J v, w⟩ = ⟨v, Jᵀ w⟩` for random `v`, `w`;
- traced gradients are unchanged.

**Eager execution, per recorded node.** Backward walks the journal in reverse (traversal, D6) and, for each node
that reaches a requested input, executes its variant's optimized VJP program directly on the caller's session.
JVP does the same with the JVP program, forward.
- `dot_general`, decompositions and other non-elementwise ops are called directly on the session. Structural ops
  produce views (D1). Extension ops go through their **registered session executor**, never through the one-op
  compile fallback (`execute_extension_op_via_runtime`). A fixed-layout CPU `dot_general` may use the prepared
  binary contraction of [#2705](https://github.com/tensor4all/tenferro-rs/issues/2705).
- A maximal run of elementwise ops in the program executes as **one fused block**. Its `Prepared` is built on the
  variant's first use and kept with the variant. It is keyed by neither shape nor graph structure: elementwise
  kernels are specialized on dtype and rank only, as measured above. It runs through the lean entry (#2796).
- Inputs are borrowed reads of retained values. Fan-in cotangents are merged, and each is freed after its last
  consumer. The seed is the caller's cotangent, of the output's shape; only the implicit unit seed of a scalar
  output is rank-0.
- After a variant's first use, nothing is replayed, transformed, lowered or prepared per call.

**Fusion.** Fusion happens inside a rule, not across recorded ops. Eager forward is not fused across ops either,
and PyTorch's eager mode fuses nothing. Fusion across ops is what the traced/jit path is for. The large
elementwise chain below is therefore expected to be slower than the current warm path, and that is accepted.

**One rule set.** Rules emit through `AdEmitter` (#2784) instead of `&mut SemanticProgramBuilder`.
- The trait covers `add_op`, `value_metadata`, resolved extents and shape-payload translation.
- It also has an **extension-op entry** (`add_extension`). For example, the LU solve rules emit
  `LinalgOp::LuSolvePrepared`.
- The public extension rule traits change. That is a breaking change, which is accepted.

**Prerequisites (#2782, #2783).**
- **Complete residual masks**, for VJP and JVP, core and extension rules alike.
  - `Rem` declares no residuals.
  - `exp` and `tanh` JVP must use the saved output: `y·dx` and `(1 − y²)·dx`.
- **Concrete output metadata** on journal nodes.
- **Inactive inputs.** Rules emit nothing for inputs that do not need a gradient.

**Higher-order AD.**
- Composable derivatives are the functional `grad` / `vjp` / `jvp`. While grad mode is enabled they return
  tracked results: they execute the variant's derived **semantic** graph op by op and record each op, so the
  result is differentiable with the ordinary rules. The optimized program is used only when nothing records.
- The recorded derivative is wired into the primal graph, not copied from it (#3235 item 3):
  - A saved primal value, such as the output of `exp(x)`, is bound to its **producer's** semantic value: the
    same node and the same output index. For a multi-output producer such as `eigh`, the values output and
    the vectors output stay distinct. No new constant leaf stands in for a saved value.
  - A subgraph that several primal consumers share stays **one node** in the derivative. Node identity is the
    shared `Arc` of the semantic node; the recorded walk never clones a primal node.
  - Leaves other than `wrt` stay dependencies of the result, so `grad(grad(x*z, x), z) = 1`.
  - Each reverse **fan-in** is an ordinary recorded `Add` of the earlier sum and the new contribution, in walk
    order. Two contributions (as in `x*x`) give one `Add`, three give two.
  - Functional calls never write leaf gradient slots. Only `backward` / `backward_with` accumulate, also when
    their output is a recorded derivative.
  - `eager/tests/saved_value_provenance.rs` and the `eigh` second-order case in `tenferro-linalg`'s eager tests
    pin these properties on the per-node route and fail if any derivative call falls back to the whole
    journal. The graph structure is asserted directly; the output index of a multi-output producer is
    checked only numerically (the `eigh` case against central differences), because `output_index` is
    crate-private.
- `backward()` never records (D1).
- There is no `create_graph` option.

**Implemented mapping (#3262).** Functional derivatives share variant planning with the value-only paths.
A fragment covers only the node outputs the pass needs: those with a cotangent in reverse mode, those that
reach the differentiated value in forward mode.
Recorded fragments bind saved values to their original producers and output indices, and record fan-in
additions as ordinary eager nodes. `no_grad` suppresses recording, not differentiation; it does not disable
leaf accumulation by `backward` or `backward_with`.

**Remaining replay fallback.** The variant walk rejects program nodes. Planning also declines nodes with
missing metadata or required residuals, signatures outside the mask limits, or unsupported fragments.
Execution can decline an unrepresentable recorded op or a missing derivative value (for example, a missing
JVP tangent). Shape-only operands need not be saved. The whole-journal path remains available; functional
calls do not write leaf slots, and backward commits leaf gradients only after obtaining a complete result.
The missing-residual and program-node regressions exercise this fallback. Full fallback coverage, device
verification, and the performance comparisons remain tracked in #3235.

**Gate for retiring the replay path.** Measure against the **current warm VJP**: same inputs, 1 thread and the pool
size. The cases:
1. `sum(x + c)` on `[2,2]`;
2. the #2774 MLP shape;
3. `sum(tanh(exp(x*x + c)))` on `[1<<20]` f32;
4. the VJP of `svd` on `[64,64]` and `[512,512]` f64.

Use the D6 baseline harness for both backward alone and tracked forward plus backward, measured after warm-up
(every variant already derived). Also report a backward whose structure changes on every call, and the
first-use cost per variant.
- Must be faster on case 1 and on the changing-structure backward.
- Must be no slower on cases 2 and 4.
- Case 3 may be slower (no fusion across ops). Report the ratio.

**Supersedes, once the gate passes.** [traced-over-trace-context.md](traced-over-trace-context.md) D2 / §3.8 for
derivative execution: there is no whole-journal replay per backward. The journal and its `Send + Sync` property
stay. It also supersedes the eager-VJP route in
[execution-engine-provider-architecture.md](execution-engine-provider-architecture.md).

**Rejected: generating the optimized graphs ahead of time into the source.** It removes the first-use cost, but
the number of variants (dtype × rank × attributes × activity) is large, generated code must be kept in step with
the rules, and the lookup it saves costs nanoseconds.

**Rejected: two tiers.** A whole-backward prepared program keyed by a record-time structural hash, plus fused
per-op fragments compiled from the derived rules on a miss. It kept fusion across ops, but needed structural
hashing, exact verification, promotion and per-shape `prepare` entries for contractions, and each fragment paid
the derived rule's transform and preparation costs above.

**GPU.** Measure the same cases on a CUDA host when one is available. On GPU, the fixed launch cost per kernel
makes the fused blocks inside a rule more valuable, and cases 1–2 should be compared against the traced path.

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

### D6. Benchmark and extract the AD traversal before the eager execution change

The part worth separating is the one that decides **in which order the graph is differentiated and which
gradients are computed and added**. It is not the rules or the runtime.

| Owner | Responsibilities |
|---|---|
| tidu | JVP forward walk and VJP reverse walk; activity from the requested inputs; the difference between an absent gradient and a numeric zero; merging fan-in cotangents. The addition itself is a callback supplied by the caller. |
| tenferro-ad and the op families | The derivative formulas (`mul`, `solve`, FFT, …); which primal values are saved; shape, dtype and complex-conjugation semantics; extension registration; recording the eager journal. |
| tenferro runtime and backends | Retained storage and views, buffer lifetimes, execution on a session, fusion, `prepare` and its caches. |

**Measurement and delivery order.** #2798 owns the first two steps. Its benchmark can be added in tenferro
while the maintainer considers reactivating tidu-rs and adding the dependency.

1. **Baseline.** Pin the current implementation at `6e8f333e` and the benchmark harness revision. Time uncached
   semantic JVP and VJP on a prebuilt short chain, a longer chain of the same ops, and a graph whose branches
   rejoin. Build the graphs outside the timed region and check the resulting derivatives. Report time per
   transform and the slope per additional node. A warm eager VJP skips the transform and cannot measure this
   cost. Also record backward alone and tracked forward plus backward for the four D3 workloads.
2. **Extraction.** Move the existing walks to tidu. The current semantic JVP/VJP drivers pass their native
   `ProgramValue` IDs and callbacks to the traversal. The comparison uses the same rules, replay path, caches
   and runtime on both revisions. Run the baseline harness on the extraction-only change with the same inputs,
   release settings, backend and thread counts. Report the paired delta, including adapter work. A scalar
   example in tidu checks the contract below.
3. **Eager execution.** Use the extracted implementation for the per-node eager VJP (#2797) and eager JVP
   (#2786). Reuse the four D3 workloads and timing boundaries, and report the original warm baseline alongside
   the staged measurements. Eager passes journal value IDs directly to tidu. Each caller keeps its existing graph
   representation.

**Status (2026-11-30).** Step 1 is merged (#2801). Step 2 is merged (#2805) against `tidu::walk`, which
tidu 0.3.0 publishes (tidu-rs#54, released as tidu-rs#56); the workspace now takes tidu 0.3.0 from crates.io.
The ownership table above is what was built: tidu owns the walks, activity, absent-versus-zero and the
moment of the cotangent merge; tenferro keeps the formulas, the builder and the `Add` callback. No tidu API beyond
#54 was needed. Step 3 (#2797, #2786) is not started by this change.

**Independence test.** A scalar example with no tenferro dependency shows:
- the two contributions of `x * x` are added;
- an input that is not connected gets an absent gradient;
- an arbitrary seed is preserved.

**Not built:** a compatibility layer for the old tidu API, a separate rule registry, or a new cache.

**History.** #1695 proposed the same extraction. It was folded into #974 and deferred, and the old tidu-rs is
archived (tensor4all/tidu-rs#48). The reason to revisit it now is concrete: eager and traced will execute the same
rules in two ways, which tests the traversal boundary in practice. Reactivating tidu-rs is a maintainer decision.

## Delivery

The plan table, with phases and dependencies, is kept up to date in the tracking issue
[#2793](https://github.com/tensor4all/tenferro-rs/issues/2793). The items are:

| Item | Issue |
|---|---|
| Tracked op reads its inputs in place | #2778 |
| Shared retained storage (leaves, `transpose`/`reshape`/`slice`/`broadcast_in_dim`, untracked inputs) | #2779 |
| Cheaper tracked-result recording; journal-reachable leaf lookup | #2780 |
| `backward()` accumulate-only, first gradient moved | #2781 |
| Complete residual masks (VJP and JVP) and journal metadata | #2782 |
| No cotangent work for inactive inputs | #2783 |
| Benchmark the current transforms and extract traversal to tidu before the eager caches | #2798 |
| `AdEmitter` for core and extension ops | #2784 |
| Per-variant derived and optimized derivative programs; eager backward executes them per node; SVD override if faster | #2797 |
| Eager JVP, per node | #2786 |
| Lean run entry for prepared programs (fused blocks) | #2796 |
| `prepare`: lower and optimize once per program, look up before lowering (required) | #2788 |
| `vjp_many` placeholder seed keeps its key | #2789 |
| Reshape at last use moves the buffer | #2790 |
| `Runtime::run` signature check without rebuilding | #2791 |
| strided-basic stride-0 load hoisting | tensor4all/strided-rs#533 |
| Bump strided, close #2773 | #2792 |
| tcontract strided routes on aarch64, per route | tensor4all/tcontract-rs#228 |

#2785 (the structural-hash whole-backward cache) was closed: the per-node eager path keeps no structure-keyed
cache. #2787 was closed on the premise that the fingerprint-keyed prepared-derivative cache would be removed; it
was not. That cache is kept for the whole-journal fallback, and a fingerprint hit is now confirmed with
`semantic_eq` (#2899).
