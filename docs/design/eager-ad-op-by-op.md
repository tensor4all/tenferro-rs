# Eager AD Overhead: Op-by-Op Eager Derivatives, Copy and Cache-Key Rules

## Status

Accepted by the maintainer on 2026-11-29. **Not implemented yet.** The code at `cca34f7c` still does what the
"Current behaviour" sections say. The tracking issue is
[#2793](https://github.com/tensor4all/tenferro-rs/issues/2793). Each work item is a separate issue and is listed
in the [Delivery](#delivery) table. When an item lands, the PR updates this document and moves the item into an
"Implemented mapping" section. This document must not describe as current something the code does not do yet.

The design comes from an audit of five reports from a Tenferro.jl developer:
[#2771](https://github.com/tensor4all/tenferro-rs/issues/2771),
[#2772](https://github.com/tensor4all/tenferro-rs/issues/2772),
[#2773](https://github.com/tensor4all/tenferro-rs/issues/2773),
[#2774](https://github.com/tensor4all/tenferro-rs/issues/2774) and
[#2775](https://github.com/tensor4all/tenferro-rs/issues/2775).
Each report was checked against the code at `cca34f7c`, and every reproducer was rerun on an Apple M2. All five
reproduce. The absolute times on the M2 are 2–4× lower than the reporter's i9-9900K, but the ratios hold.

## Four root causes

| # | Root cause | Reports |
|---|---|---|
| R1 | Values that are already owned, compact and immutable are copied **by contract**. `to_contiguous_read` always copies. Eager structural ops duplicate their source. `AdValueRecord` and `RetainedValue` each own an `AllocationGroup`, so they cannot share storage. | #2771, #2774, #2775 |
| R2 | Cache keys are computed **after** the work they cache. `prepare` lowers and resolves before its lookup. Eager backward replays the whole journal before its lookup. | #2772, #2774 |
| R3 | Eager backward and eager JVP **build, compile and prepare a program on every call**, although that compilation buys nothing on CPU today (see [D3](#d3-eager-derivatives-run-op-by-op)). | #2774, #2775 |
| R4 | strided-basic's one- and three-operand inner loops have **no stride-0 fast path**. | #2773 |

## Decisions

### D1. Copy only to meet a layout requirement

- A value is copied only when a consumer needs a layout the value does not have. Belonging to a particular API
  layer is never a reason to copy.
- Sharing happens at the retention level. [#1938 D2](tensor-session-redesign-1938.md) already forbids copying
  elements to promote an owner into retention, and says an ordinary host tensor carries no `Arc`. The fix
  enforces that decision; it does not change it:
  - one retention container, shared by `Arc` among the eager value, the AD record and residuals;
  - an eager value is that container plus a layout;
  - `transpose`, compatible `reshape` and `slice` create layouts, not copies.
- A boundary that needs a compact owner copies once and explicitly: `into_value` on a shared value returns
  `NotUnique`, and FFI hand-off copies.
- **Checked engine fact.** CPU `dot_general` already consumes transposed, permuted and conjugated views without a
  copy:
  - fused permutations go to faer with swapped strides;
  - non-fusable ones go to tcontract's packed driver;
  - conjugation goes through the conj flags.

  On aarch64 the strided faer route is 1.5–2× slower than compact operands; that is handled upstream as
  tensor4all/tcontract-rs#228.

### D2. A cache key must be computable without doing the cached work

- Key every program cache on inputs known before the cached work runs:
  - semantic fingerprint;
  - options;
  - runtime identity and epoch;
  - targets;
  - input signature.
- Confirm a fingerprint match with exact structural equality, as `program/identity.rs` requires.
- `Runtime::prepare` gets a front cache with this key ([execution-engine-provider-architecture.md](execution-engine-provider-architecture.md)
  already specifies the root key this way). Lowering is memoized per program and options, and the root digest is
  computed once.
- Eager backward stops needing a program cache at all ([D3](#d3-eager-derivatives-run-op-by-op)).
- **Deferred:** hash-consed identity at node construction (a Merkle hash per node). It is the general form of
  this rule but is not needed by any current item.

### D3. Eager derivatives run op by op

Eager backward and eager JVP execute the existing semantic AD rules **op by op on concrete values**, by default.
The traced/jit path (`AdContext::vjp` / `vjp_many` / `jvp`, `GraphCompiler`, `Runtime::prepare`) is unchanged.

**Rationale.** The compiled eager backward runs `optimize_exec_program`. That pass list contains no elementwise
fusion, no CSE and no memory planning. Each pass it does contain has an op-by-op equivalent:

| Compiled-path pass | Op-by-op equivalent |
|---|---|
| `transpose_folding` | strided views, which `dot_general` consumes without a copy |
| `conj_sinking`, `dot_conj_folding` | conj flags |
| dead-code elimination | a reachability walk, plus rules that skip inactive inputs |
| `populate_last_use` | reference-count drop |
| `cancel_double_neg` | none; the effect is negligible |

Meanwhile every backward pays for the compile pipeline:
- a replay of the whole journal, at about 4.6 µs per recorded op on an i9;
- a cache lookup;
- copies of leaves, residuals and the seed;
- the prepared run.

**One rule set, two execution strategies.** This is the fallback that #1460 accepted ("a direct executor that
interprets the semantic AD rule fragments per operation… single rule set, two execution strategies"). Eager VJP
worked this way before tidu was retired (#1303 `EagerPrimitiveBuilder`). It was removed together with tidu, not
on its merits. The work proceeds in four steps:

1. **`AdEmitter`.**
   - Rules emit through an `AdEmitter` trait instead of `&mut SemanticProgramBuilder`.
   - The trait carries what rules use today: `add_op`, `value_metadata`, resolved extents, and shape-payload
     translation.
   - No rule inspects a value's producer or other uses, so this abstraction is sufficient.
   - The public extension rule traits change too. That is a breaking change, which is accepted.
2. **`GraphEmitter`.** This is today's builder; traced/jit keeps using it.
3. **`EagerEmitter`.** It executes each emitted op on the borrowed session through the untracked `_read`
   dispatch. Structural ops stay as views:
   - `Transpose` and compatible `Reshape` become layouts;
   - `BroadcastInDim` becomes a stride-0 layout;
   - `Conj` becomes a flag;
   - a `Constant` is a rank-0 tensor, so the `select` VJP's zero costs one scalar.
4. **Driver.**
   - Walk the eager journal in reverse (or forward, for JVP) topological order, restricted to the nodes that
     matter.
   - Bind each node's primal values from its residuals and its metadata from the journal.
   - Accumulate cotangents, and free each one after its last consumer.

**Prerequisites.**
- Residual masks must be complete. Op-by-op execution cannot recompute an undeclared primal value. `Rem` is a
  known gap.
- Journal nodes must record their concrete output metadata.
- Rules must skip the cotangent work for inactive inputs. On the compiled path, dead-code elimination hides
  this cost.

**Higher-order AD.**
- Functional `grad` / `vjp` / `jvp` return tracked results while grad mode is enabled: the emitter dispatches
  through the tracked eager op path, so the derivative ops are recorded like user ops.
- `backward()`, which accumulates into leaf gradients, runs untracked by default, as with PyTorch's
  `create_graph=False`. An explicit option records.
- This changes `backward`'s behaviour; it is breaking and accepted.

**Supersedes.**
- [traced-over-trace-context.md](traced-over-trace-context.md) D2 / §3.8, for derivative execution: backward is
  no longer replayed through the canonical builder. The journal itself and its `Send + Sync` property stay.
- The eager-VJP route in [execution-engine-provider-architecture.md](execution-engine-provider-architecture.md).

**GPU.** On GPU, each emitted op is its own launch, costing about 5–9 µs on the host
([gpu-eager-per-op-cost-2079.md](gpu-eager-per-op-cost-2079.md)). The default is still op by op. If the GPU MLP
backward measures a regression, that is a follow-up, not a reason to keep the replay path.

**Reopening this decision.** If elementwise fusion or memory planning is added to the compiled path later, the
compiled eager backward could win again. Reopen this decision only with a measurement that shows it.

### D4. Stride-0 operands are fixed in strided-basic

- `inner_loop_map1` / `inner_loop_map3` hoist a stride-0 operand out of the loop, as `inner_loop_map2` already
  does (tensor4all/strided-rs#533). tenferro-rs then bumps the strided family.
- The `select` VJP keeps its broadcast constant zero.
  - Rejected: `cotangent * convert(condition)`. It would leak NaN/Inf from the branch that was not selected,
    since `0 * NaN = NaN`; `zero_constant_like` exists to prevent exactly that.
  - Rejected: a compact zero. It would add a full-size allocation and fill to every `select` VJP.
- **Deferred:** tile-based execution in strided-basic. It would also cover #2752 and tensor4all/strided-rs#526.

### D5. Performance contracts are counters

Each item is accepted against exact, deterministic counters, not timing assertions:
- bytes allocated, measured by a counting global allocator in a dedicated integration test;
- lowering or `compact_digest` calls on a prepare hit;
- prepare/compile calls during an eager backward;
- registry lock acquisitions per tracked op.

Timings are reported in the PR, not asserted in tests.

## Delivery

| Item | Issue | Depends on |
|---|---|---|
| Tracked op reads its inputs in place | #2778 | — |
| Shared retained storage (leaves, structural views, untracked inputs) | #2779 | — |
| Cheaper tracked-result recording | #2780 | #2778; after #2779 if concurrent |
| `store_grads` moves first-time gradients | #2781 | — |
| Complete residual masks and journal metadata | #2782 | — |
| No cotangent work for inactive inputs | #2783 | — |
| `AdEmitter` for core and extension rules | #2784 | — |
| Eager backward op by op | #2785 | #2782, #2784 (#2783 recommended) |
| Eager JVP op by op | #2786 | #2784, #2785 |
| Exact equality on prepared-derivative fingerprint hits | #2787 | obsolete once #2785 lands |
| Prepared-plan front cache | #2788 | — |
| `vjp_many` placeholder seed keeps its key | #2789 | — |
| Reshape at last use moves the buffer | #2790 | — |
| `Runtime::run` signature check without rebuilding | #2791 | — |
| strided-basic stride-0 fast paths | tensor4all/strided-rs#533 | — |
| Bump strided, close #2773 | #2792 | strided-rs#533 |
| tcontract transposed-operand route on aarch64 | tensor4all/tcontract-rs#228 | — |
