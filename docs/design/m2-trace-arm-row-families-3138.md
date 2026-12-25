# M2: the Trace Arm, the Row-Family Op Contract, Schedule and Measurement (#3138)

## Status

**Accepted design, partly implemented.** The `SoftmaxRow` and `NormRow` semantic ops have landed for the
CPU; see the [implemented mapping](./nn-ops-speed.md#implemented-mapping). The chain kernel and the
CUDA rows have not. This document is Phase 1 of M2 in
[#3138](https://github.com/tensor4all/tenferro-rs/issues/3138).

It builds on [nn-ops-speed.md](./nn-ops-speed.md). That document describes how the row families are built
(passes, retain/recompute, long rows, masks, the `strided-nn` API, the CUDA splice). Its
[Open decisions](./nn-ops-speed.md#open-decisions) section lists three questions, D1–D3, that #3138
records as open. This document:

1. settles D1, D2 and D3 (§1). Each has one answer, the rejected alternative and the reason;
2. fixes the op contract for `SoftmaxRow` and `NormRow` (§2). The `t4a-cuda-kernels` release lane
   implements it; 0.5.1 has neither op;
3. specifies the trace arm (§3): how a traced chain of NN ops becomes one family call, including
   `y = -softmax(tanh(x), axis)`;
4. fixes the schedule, meaning what lands in which phase and who measures what (§4), and the
   measurement plan (§5).

The first implementation PR moves D1–D3 in `nn-ops-speed.md` from "Open decisions" to closed and links
here. This PR does not edit that file: the scope is one new file and one index line.

Inputs read: tenferro-rs `origin/main` at `52861eea9` (root `Cargo.toml`: `strided-nn = "0.18.0"`,
`t4a-cuda-kernels = "=0.5.1"`, ABI 17), `crates/tenferro-runtime/src/row_stages.rs`, the #3138 body and
comments, and the owner decisions in #3181 (D1–D8). No benchmark was run for this document.

Owner decisions this document does not reopen: #3181 D3 (core owns the row-family kernels and the NN
crate exposes the public ops), D4 (the fusible extension body and row prologue/epilogue stages, chosen
after AD), D6 (XLA fusion is observed, not required) and D8 (tenferro-benchmark arms and pins). Also #3138
Decision 2: folded elementwise stages are bit-identical to the per-instruction path, and tolerances
apply only to the CUDA online recurrences.

## 1. The three open decisions, settled

### D1. Eager placement after Step 3

> **D1. Eager placement after Step 3.** When and through what does eager reach the families?
> (a) As the issue reads: eager (tracked, untracked, AD) moves in Step 4, after both families are done on
> both backends. (b) Per family as it lands: untracked eager and the direct API switch to a family as
> soon as it passes its checks in Step 3 (…); tracked eager and eager AD follow in Step 4 with the
> semantic op and its `ResidualSpec`. (c) Eager runs a one-op trace program and so reaches the family
> through the trace executor.

**Decision: (b), per family as it lands.** The family PR that adds `SoftmaxRow` on CPU also switches the
direct API and untracked eager to it, through the one backend row hook of nn-ops-speed §2.5. The same
applies later to CUDA `SoftmaxRow`, then CPU and CUDA `NormRow`. Tracked eager and eager AD switch in the
phase that records the single semantic node with its `ResidualSpec` (§4, Phase 6). Each family PR deletes
the code it replaces: the axis-0 `softmax_read` fast path goes with CPU `SoftmaxRow`, and the switch
happens as soon as the family passes its checks. **Rejected: (a)**, because it holds a measured win back
until the last family lands, and one large late switch is the riskiest form of the dual-path migration
that the completion criterion allows only temporarily. **Rejected: (c)**, because it adds per-call
planning and program lookup to the eager hot path. #3181 D5 bounds eager small-input cost at 1.5x of
the core-op path, and (c) spends that budget on machinery that a direct call does not need.

### D2. The Step 3 numeric contract

> **D2. Step 3 numeric-contract details.** (a) CPU comparison against `composite.rs`: bitwise, or
> tolerance for finite values with exact special values? (b) Norm scaling: `composite.rs` moves from
> `* (1/n)` to `/ n`, or `strided-nn` moves to `* (1/n)`? (c) All-`-inf` unmasked softmax row with a
> large `|dy|`: is the family's exact `0` the contract? (d) CUDA tolerance and `Reproducible`: are fixed
> split counts from the shape the meaning of `Determinism::Reproducible` for the CUDA families? (e) Masked
> VJP and `dy` at masked entries: `composite.rs` re-masks its outputs (option a) or stays as it is
> (option b)?

**Decision, as one contract:**

- **(a) Finite values are compared with a tolerance; special values must match exactly.** The CPU families are compared with `composite.rs`
  under a dtype-specific tolerance for finite values. Special values (`NaN`, `±inf`, exact `0` at masked
  entries, all-masked rows, all-`-inf` rows, empty axes) must agree exactly. Each family is also
  bitwise invariant across thread counts (and across SIMD levels for `NormRow`). The tolerance values
  are fixed in the Phase 3 PR from the measured spread on the §5 shapes, next to the activation
  tolerance. *Rejected: bitwise against `composite.rs`*, because it would force one summation order on
  both the composite's backend `Sum` and `strided-nn`, and that would throw away the `strided-nn`
  lane-accumulator speed for a property that no caller needs.
- **(b) `composite.rs` moves to division by `n`.** It already matches `reduce_mean`, `strided-nn` and the
  more accurate rounding. Its own outputs change by at most 1 ulp. *Rejected: moving `strided-nn` to
  `* (1/n)`*, because it would make the optimized library less accurate in order to copy a reference
  detail.
- **(c) The contract is an exact `0`.** For an unmasked all-`-inf` row, `dx = 0` for every finite `dy`. The
  composite's documentation already promises a finite gradient there. The Phase 3 PR pins the
  composite with a test and fixes it if it produces `NaN`. *Rejected: copying the composite's
  overflow-to-`NaN`*, because it breaks the documented promise.
- **(d) Yes.** `Determinism::Reproducible` on CUDA means that split counts and reduction order are a function of
  the shape and dtype alone. `Fast` may size splits from the SM count. The CUDA tolerance against the CPU
  family is fixed in Phase 4 from measurement. *Rejected: "Reproducible = bitwise equal to CPU"*,
  because online recurrences on CUDA cannot match a CPU source-order sum without giving up the
  one-read schedule.
- **(e) Option (a): `composite.rs` re-masks its outputs.** `masked_softmax` and `masked_log_softmax` in `composite.rs` re-mask their outputs.
  AD therefore zeroes `dy` at masked entries before it reduces, and the gradient at a masked entry is
  exactly `0` for any `x` and any `dy`. `dot` / `sum(dy)` run over unmasked entries only (nn-ops-speed
  §1.5). This changes recorded behaviour. Today a nonzero `dy` at a masked entry shifts the unmasked
  gradients of `masked_log_softmax` by `O(1)`, and an infinite `dy` at a masked entry poisons a
  `masked_softmax` row with `NaN`. The Phase 3 PR names the change in its body and in the composite
  rustdoc. *Rejected: option (b), keeping the composite as it is*, because it writes into the
  contract a gradient that depends on cotangents of entries that the op defines as absent. It would
  also make the families reproduce that dependence, so the masked VJP would need the extra all-entry
  reduction that (a) removes.

### D3. The form of the CUDA families in `t4a-cuda-kernels`

> **D3. Form of the CUDA families in `t4a-cuda-kernels`.** (a) A row-plan emitter with prologue/epilogue
> slots, or (b) a fixed set of catalogued entries per flag combination, with trace folding added later?

**Decision: (a), a row-plan emitter.** It sits beside `emit_fusion`:
`RowPlan → emit_row(plan) → (source, manifest, artifact key)`. The standalone families are `emit_row`
with empty stage slots, and the trace arm fills the slots (§3). The kernel crate stays the only producer
of row arithmetic. **Rejected: (b)**, because the trace arm needs prologue/epilogue folding for its
acceptance criterion (one launch for `-softmax(tanh(x))`). With (b), the catalogued standalone entries and
the later emitted folded kernels would be two producers of the same arithmetic, and the completion
criterion would then require deleting one of them. (b) also multiplies catalogue entries by
`log × masked × schedule × dtype` (and by `center × has_weight × has_bias × emit_stats` for norms).

## 2. The op contract

This section is the contract that both backends implement and that `t4a-cuda-kernels` releases. The
tenferro semantic ops (`softmax`, `log_softmax`, `masked_softmax`, `masked_log_softmax`, `layer_norm`,
`rms_norm`) keep the semantics of `composite.rs` as amended by D2. The families below are what they
lower to.

### 2.1 Common rules

- **Dtypes.** `f32` and `f64` for every float operand and output. The mask is `u8` (`0` = masked out, any
  other value = kept), one byte per logical element. Complex, half and integer dtypes are refused, and
  `composite.rs` keeps serving no dtype that the families refuse (it is real-float only today).
- **Layout.** Every operand is a compact column-major `[inner, axis_len, outer]` slice. Element `(i, j, o)` sits
  at `i + inner * (j + axis_len * o)`. Tenferro resolves views before the call (nn-ops-speed §1.8):
  permuted-compact views are remapped, and any other view is materialized once into pooled storage.
  The families never see strides other than through the mask maps.
- **Schedule.** `Contiguous` when `inner == 1`, `Tiled` otherwise. The shape alone chooses it, and both
  backends implement both schedules.
- **Short or long row.** Chosen from the shape, the dtype and a per-backend constant (nn-ops-speed §1.4),
  never from the thread count or the SM count.
- **Zero-element calls.** `axis_len == 0`, or `inner * outer == 0`, is a successful no-op that writes
  no element. This is what `softmax_axis` already does. Divergence 7 (`EmptyWidth`) is removed.
- **No partial writes on error.** Every check in §2.4 runs before the first write to any output.
- **Aliasing.** Outputs never alias inputs. `dx` may alias `dy` only where §2.2 or §2.3 says so.

### 2.2 `SoftmaxRow`

| | Forward | VJP |
|---|---|---|
| Code-affecting parameters | `log: bool`, `masked: bool`, mask map classes, schedule, short/long, `reproducible`, prologue/epilogue plans | same, without stages |
| Inputs | `x: [inner, axis_len, outer]`; `mask: u8` with its maps when `masked` | `y` (the forward output), `dy`, both `[inner, axis_len, outer]`; `mask` when `masked` |
| Outputs | `y: [inner, axis_len, outer]` | `dx: [inner, axis_len, outer]` (may alias `dy`) |
| Scratch | CPU: `softmax_row_scratch_len`; CUDA: `[rows, chunks, 2]` partials for long rows only | CPU: `softmax_row_scratch_len`; CUDA: `[rows, chunks, 1]` for long rows |
| Semantics | nn-ops-speed §1.2 (NaN-propagating max, `lowest_finite` / `min_positive_normal` guards), masked entries read as `-inf` | `log = false`: `dx = y * (dy - Σ y·dy)`; `log = true`: `dx = dy - exp(y) * Σ dy`; masked: sums over unmasked entries only, `dx = 0` written by select at masked entries (D2e) |

Mask maps: `inner: Linear(stride) | Table`, `axis_stride` (`0` = broadcast along the axis), and
`outer: Linear(stride) | Table`. On CUDA a `Table` is a device `u32`/`u64` index buffer that tenferro
uploads once per call from pooled scratch.

### 2.3 `NormRow`

| | Forward | `vjp_input` | `vjp_params` |
|---|---|---|---|
| Code-affecting parameters | `center` (layer_norm = true, rms_norm = false), `has_weight`, `has_bias`, `emit_stats`, schedule, short/long, `reproducible`, stage plans | `center`, `has_weight`, schedule | `center`, `has_weight`, `has_bias`, schedule |
| Runtime parameters | `eps: T` (passed as the op's dtype) | — | — |
| Inputs | `x`; `weight: [axis_len]` and `bias: [axis_len]` when present | `x`, `mean` (when `center`), `inv`, `weight` (when present), `dy` | `x`, `mean` (when `center`), `inv`, `dy` |
| Outputs | `y`; with `emit_stats`: `mean: [inner * outer]` (when `center`) and `inv: [inner * outer]` (`inv_std` or `inv_rms`) | `dx` (may alias `dy`) | `dweight: [axis_len]` (when `has_weight`), `dbias: [axis_len]` (when `has_bias`) |
| Scratch | long-row partials `[rows, chunks, 3]` (`count, mean, M2`) or `[rows, chunks, 1]` (`sum_sq`) | long-row partials | fixed-chunk partials `[chunks, axis_len, 1 or 2]`, combined in ascending chunk order |
| Semantics | nn-ops-speed §1.2, with `/ n` (D2b), `inv = rsqrt(var + eps)` through `t4a_cuda_rsqrt` on CUDA and `1 / sqrt` on CPU, affine `((x − mean)·inv)·w + b` without contraction | centers the corrected cotangent `g_c = g − xhat·mean(g·xhat)`; rms needs only `mean(g·xhat)` | reductions over `i` and `o` for each `j` (nn-ops-speed §1.7) |

`rms_norm` with `bias` is in the contract (divergence 6). `eps` is not range-checked by the families.
Tenferro validates it as `composite.rs` does, in the order `ensure_runtime` → dtype → axis →
mask/affine/`eps`, the same order on all three entry points.

### 2.4 Error cases

The kernel crate (`plan_row`) and `strided-nn` each return a typed error before any write. Tenferro maps
each of them to a structured runtime failure (`docs/design/structured-runtime-failure-reasons.md`).

| Error | Raised by | When |
|---|---|---|
| `UnsupportedDtype` | both | operand dtype outside `f32`/`f64`, or a mask that is not `u8` |
| `DtypeMismatch` | both | float operands (and outputs) do not share one dtype |
| `ShapeMismatch` | both | an operand or output length differs from what `[inner, axis_len, outer]` and the flags require (for example `weight.len() != axis_len`, or `inv.len() != inner * outer`) |
| `MissingOperand` / `UnexpectedOperand` | both | a flag and the presence of its operand disagree (`masked` without a mask, `has_bias` without `bias`, `center` without `mean` in a VJP, …) |
| `MaskMapOutOfRange` | both | a mask map addresses past the mask buffer |
| `ScratchTooSmall` | both | caller scratch is shorter than `*_scratch_len` (CPU) or the planned partial buffer (CUDA) |
| `IndexOverflow` | CUDA | `inner * axis_len * outer` or a partial-buffer extent exceeds the index width of the emitted kernel |
| `ParameterBudget` | CUDA | the emitted plan exceeds the launch parameter budget (stage plans count toward it) |
| `InvalidStage` | both | a prologue/epilogue plan that is not unary elementwise, does not share the row dtype, or reads anything other than the row value |

Refusals that are not errors of the family: a `Bool` input to a non-masked family, a complex input, or a
non-resolvable view. Tenferro reports these as `Unsupported` before it calls the family, and the
composite path does not run silently in their place. During migration a declined case runs the composite
only where the completion criterion allows a dual path, and a per-thread counter test records which path
ran.

### 2.5 What `t4a-cuda-kernels` releases

Phase 2 contents. Version and ABI numbers are indicative until the release PR fixes them.

- `RowPlan { family: Softmax { log, masked } | Norm { center, has_weight, has_bias, emit_stats },
  dtype, schedule, mask_maps, prologue: Option<FusionPlan>, epilogue: Option<FusionPlan>, reproducible }`.
- `emit_row(&RowPlan) -> (source, manifest, artifact key)` and `plan_row(&RowPlan, shape, scratch) ->
  Result<LaunchGeometry, RowPlanError>` with the §2.4 errors.
- The entries emitted from it: `softmax_row` (fwd, vjp); `norm_row` (fwd, `vjp_input`, `vjp_params`);
  `row_partials` / `row_combine` for long rows; `params_combine`. Each in both schedules.
- Stage fragments are rendered through the same `abi.cuh` helpers as `emit_fusion`, with `--fmad=false`, so
  a folded stage is bit-identical to its standalone region (#3138 Decision 2). The external byte mask is
  a row-plan operand, separate from `FusionOp`'s internal masks, so the "mask is never a live-out"
  invariant (`fusion.rs`) stands.
- Helpers reused unchanged: `t4a_cuda_rsqrt`, `t4a_cuda_exp`, `t4a_cuda_log`, `t4a_cuda_max` (NaN-propagating).
- A C ABI revision bump (17 → 18) and a new minor release (indicatively 0.6.0). No `t4a-cuda-runtime`
  change is expected.

The tenferro pin (`t4a-cuda-kernels = "=0.5.1"`) does not move in this phase. It moves in Phase 4,
together with the pin comment, `gpu-backend-design.md` (Dependency Source) and the GPU gate.

## 3. The trace arm

The #3181 evidence has trace at 14 launches for `log_softmax` and 15 for `layer_norm`, against 10 in
direct and eager. The cause is that trace records the composite decomposition. M2 changes what trace
records and how the planner groups it.

### 3.1 What trace records

Each of the six ops is recorded as **one node of the internal core vocabulary**. #3181 D3 makes it a
core primitive that the NN crate calls. It is not an `ExtensionOp` and not a decomposition. The node
carries the family parameters of §2 as attributes, and `ResidualSpec` follows nn-ops-speed §1.3 (`y`;
`y, mask`; `x, weight?, mean, inv_std`; `x, weight?, inv_rms`). After AD, the backward entries are
nodes of the same family (`SoftmaxRowVjp`, `NormRowVjpInput`, `NormRowVjpParams`). The node lowers to
XLA through its `composite.rs`-equivalent standard ops (M3, #3183). Native planning never emits the
composite.

### 3.2 Row instructions in the execution program

`row_stages.rs` already picks a unary elementwise prologue and epilogue around a row instruction. It
applies the keep-separate check (`UseCounts::only_read_by_next`) on the post-AD program, and
`PreparedRowExecutor` runs them, today as separate elementwise passes. M2 changes three things:

1. **Primary and side inputs.** `select_row_stages` currently declines any row instruction with more than
   one input or output. M2 marks input 0 (`x`, or `y`/`dy` for VJPs) as the **primary** row input, the
   only one a prologue may feed. `mask`, `weight`, `bias`, `mean` and `inv` become **side inputs** that
   pass through unstaged. Output 0 is the primary output that an epilogue may consume. The `emit_stats`
   outputs are side outputs and always stay materialized, because AD reads them. `RowKernel` grows to
   take side inputs and produce side outputs. The keep-separate rule is unchanged.
2. **Folding into the kernel.** The executor passes the selected stages to the family (`strided-nn`
   `Stages { prologue, epilogue }` through the `ChunkStage` trait on CPU; the `RowPlan` stage slots on
   CUDA) instead of evaluating them as separate programs. The fallback that runs a stage separately stays
   only for stages the family refuses (`InvalidStage`), and a counter test covers it.
3. **Bias-free scope.** Stages are unary chains over the row value. A rank-1 bias producer
   (`BroadcastInDim`) stays a separate region in M2, as #3138's acceptance says.

### 3.3 The chain kernel `y = -softmax(tanh(x), axis)`

| | Forward program after planning | Launches / invocations |
|---|---|---|
| CUDA | `SoftmaxRow { log: false }` with prologue `tanh` and epilogue `neg`, one `emit_row` plan | **1 launch** for short rows; 2 for long contiguous rows (`row_partials` + `row_combine`), reported as such |
| CPU | one `softmax_row_forward` call with the same stages | **1 family invocation**, no full-size staging between ops |

The prologue is recomputed in every pass that reads `x` (nn-ops-speed §1.9). On short rows this is free,
because the row is on chip. The chain is tested for both axis layouts (`axis = 0`, `inner == 1`;
`axis = 1`, `inner > 1`) and both dtypes, and its output must be bitwise equal to the standalone
`tanh`, standalone `SoftmaxRow` and standalone `neg` fed through materialized intermediates. Under AD
the forward `tanh` output is a residual of `tanh`'s VJP, so the keep-separate check leaves `tanh` as its
own region in the differentiated program. That is the correct result, and a test asserts it.

When `tanh` comes from an extension (#3181 D4, `fusible_elementwise_body`), the same planning applies,
because the body becomes a core elementwise program through `build_elementwise_fusion_plan`. M2's
acceptance runs the chain once with the core `tanh` and once with a test extension exposing the same
body. Both must produce one launch and identical bits.

## 4. Schedule

| Phase | Lands | Where | Gate |
|---|---|---|---|
| **1** | This document and one index line | tenferro-rs | review only; no code, test or Cargo change |
| **2a** | `RowPlan`, `emit_row`, `plan_row`, the entries of §2.5, ABI 18, release (indicatively 0.6.0) | t4a-cuda-kernels (release lane, p697.2) | kernel-crate tests against a CPU reference on the §2 contract; A100 correctness run (correctness evidence only) |
| **2b** | `softmax_row_*` / `norm_row_*` families, `ChunkStage`, uninitialized scratch, divergences 3–10 of nn-ops-speed §1.6; 0.18.x entries become wrappers | strided-rs (`strided-nn` 0.19.0) | bitwise thread-count invariance tests; library-level paired timing vs 0.18.0 axis-0 path |
| **3** | CPU `SoftmaxRow`: semantic op (§3.1), trace row instruction with folded stages (§3.2), direct API and untracked eager switched (D1), `composite.rs` amended (D2b, D2c, D2e) with its tests, `strided-nn` bump, axis-0 `softmax_read` path deleted; `nn-ops-speed.md` Open decisions closed | tenferro-rs | §5 CPU rows by the bench lead; reachability counter tests for all three entry points |
| **4** | CUDA `SoftmaxRow` and the chain kernel on CUDA; `t4a-cuda-kernels` pin moved to the Phase 2a release in one PR with the pin comment and `gpu-backend-design.md`; `FusedRegionKernels` bound/`clear`/stats fixed first | tenferro-rs | local A100 GPU gate (`gpu-validated-locally`); §5 CUDA rows by the bench lead |
| **5** | `NormRow` (layer_norm, rms_norm with bias) on CPU then CUDA, forward and both VJPs | tenferro-rs | §5 norm rows |
| **6** | Tracked eager and eager AD record the single node (D1 (b), second half); higher-derivative tests; unused default `Engine::softmax_read` trait method and its doc example removed (override and callers already deleted in Phase 3) | tenferro-rs | §5 tracked-eager rows; M2 completion criterion |

Phases 2a and 2b run in parallel. Phase 3 needs 2b. Phase 4 needs both 2a and 3: it depends on Phase 3's
`SoftmaxRow` semantic op, the `Engine` row hook, the trace row-stage plumbing (§3), the D2 composite
change, and the CPU `SoftmaxRow` tolerance baseline, which is fixed in Phase 3 (D2(a)); D2(d) fixes the CUDA tolerance against it during Phase 4.

**Who measures what.**

- *Core (tenferro-rs workers).* Correctness and reachability on every phase. Launch counts and
  allocation counts from the in-repo counters. A100 correctness runs through the local GPU gate, which
  are correctness evidence only and never published numbers. The dry run of every §5 campaign (below).
- *Release lane (t4a-cuda-kernels).* Kernel-crate correctness against the §2 contract. Its own timing of
  the emitted kernels is informational.
- *strided-rs lane.* Library-level paired timing of the new families against the 0.18.0 entries, and
  thread scaling at the §5 shapes.
- *Bench lead (tenferro-benchmark).* Every published number: submits the jobs, owns the pins, renders the
  Pages report.

## 5. Measurement plan

### 5.1 What is measured

Case IDs keep the tenferro-benchmark naming (#3181 D8). The rows:

| Case | Shapes | Axis |
|---|---|---|
| `softmax`, `log_softmax` | `[1024, 1024]` (`n = 2^20`), `[1024, 64]`, one long-row shape `[2^18, 4]` reduced along the long axis | `axis = 0` and `axis = 1` reported as separate rows (tenferro-benchmark#626) |
| `masked_softmax`, `masked_log_softmax` | same, with a full mask and a per-row (`axis_stride = 0`) mask | both |
| `layer_norm`, `rms_norm` (with and without affine) | same | both |
| chain `-softmax(tanh(x))` (new case ID, named by the bench lead) | `[1024, 1024]` | both |
| backward of each (tracked eager and trace AD) | `[1024, 1024]` | both |

Dtypes: `f64` (the #3181 evidence) and `f32`. Arms: direct, untracked eager, tracked eager, trace (XLA
joins in M3). Comparators: PyTorch eager for unmasked ops. For masked ops, the same backend's unmasked
sibling (target ≤ 1.2x) plus JAX. Each row reports, separately:

- median latency in µs and the interquartile range, steady state, with compilation excluded and reported
  on its own;
- launch count on CUDA, or family invocations on CPU, from the tenferro-benchmark#624 mechanism;
- memory passes: DRAM bytes read and written per call divided by the operand bytes, from Nsight Compute
  where the host allows it, otherwise derived from the plan and labelled "derived";
- temporary allocations per call;
- the ratio to the comparator.

### 5.2 Hosts and pins

| Backend | Host | Conditions |
|---|---|---|
| CUDA | the A100 80GB PCIe lane that produced tenferro-benchmark#624 | `GPU_BENCH_CPU_SELECT` set, so the host side is pinned (the #3181 trace arm was not); never a shared workstation or a Slurm GPU host with boost on |
| CPU | evo2 (Ryzen AI MAX+ 395) | performance governor, boost off (the recorder refuses otherwise), threads 1, 4 and 8, `env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS` |

Pins recorded with every run: the tenferro-rs commit in tenferro-benchmark `pins/` and in campaign-toolkit
`stack/stack-pins.yaml`, the `strided-nn` and `t4a-cuda-kernels` versions resolved in that commit's
`Cargo.lock`, the NN crate revision once M1 has it, and the PyTorch, JAX, CUDA driver and toolkit
versions. A row without its pins is not published.

### 5.3 The dry-run rule

Core never submits an sbatch job to evo2 and never starts a published run on the A100 lane. For each
phase gate, a core worker prepares the campaign entry (cases, arms, pins) and runs the harness in its
dry-run mode. The dry run renders the job script and the resolved pins without submitting anything, and
the worker attaches the rendered output to the PR. The bench lead reviews it, submits the job, and
posts the result on the PR. A phase PR is ready for its performance verdict only when that result is
attached.

### 5.4 Numbers that go into each phase PR body

- The table of §5.1 rows touched by the phase: `case_id`, axis, dtype, arm, median µs, launches or
  invocations, memory passes, allocations, comparator µs and ratio. The before column is current `main`
  at the pinned commit, and the after column is the PR head.
- For the chain case: launches (target 1 on CUDA short rows, 1 invocation on CPU) and the bitwise-parity
  test result.
- For masked rows: the ratio to the unmasked sibling and the JAX number.
- Host, thread count, pins and the bench run ID or link.
- Any row that misses its target, stated as missed with its number. Every gate is measured on current
  `main`, not estimated.

## Related

- [#3138](https://github.com/tensor4all/tenferro-rs/issues/3138) (M2), #3181 (D1–D8), #3182 (M1), #3183
  (M3), #3184 (M4), #3140, tenferro-benchmark#624, tenferro-benchmark#626.
- [nn-ops-speed.md](./nn-ops-speed.md), [gpu-backend-design.md](./gpu-backend-design.md),
  [xla-backend.md](./xla-backend.md), [structured-runtime-failure-reasons.md](./structured-runtime-failure-reasons.md).
