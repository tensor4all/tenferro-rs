# NN Ops at PyTorch Speed: Row Families, the `strided-nn` API and the CUDA Splice

## Status

**Partly implemented.** The Step 2 activation semantic ops and the CPU `SoftmaxRow` semantic ops have landed; see
[Implemented mapping](#implemented-mapping). The rest is a specification for Steps 2 and 3 of the tracking issue
[#3138](https://github.com/tensor4all/tenferro-rs/issues/3138). The issue body is the specification
of record for goals, ownership, the completion criterion and the closed decisions; this document
specifies *how* Step 3 and the parts of Step 2 that touch CUDA are built, and lists the decisions
that remain open (see [Open decisions](#open-decisions)).

Read at tenferro-rs `6ce8cc43b`, `strided-nn` 0.18.0 and `elem-simd-math` 0.1.3 (the `Cargo.lock`
versions), and `t4a-cuda-kernels` 0.5.1 (the exact pin). No benchmark was run for this document; every
performance statement below is a target that Step 1 and the per-step gates measure.

When an item lands, its PR updates this document and moves the item into an "Implemented mapping"
section. Outside that section, nothing here describes current behaviour unless it says so.

Contents:

1. [Step 3: row families with dependent reductions](#1-step-3-row-families-with-dependent-reductions)
2. [The `strided-nn` CPU API](#2-the-strided-nn-cpu-api)
3. [CUDA: the Step 2 activation splice and the Step 3 kernel additions](#3-cuda-the-step-2-activation-splice-and-the-step-3-kernel-additions)
4. [Implemented mapping](#implemented-mapping)
5. [Open decisions](#open-decisions)

### Terms

- **Row**: one reduction slice, the `axis_len` elements that one output statistic depends on.
- **`[inner, axis_len, outer]`**: the column-major view of a tensor reduced along one axis, with element
  `(i, j, o)` at `i + inner * (j + axis_len * o)` (the `strided_nn::AxisShape` convention). `inner` is the
  product of the extents before the axis, `outer` the product after it.
- **Contiguous schedule** (`inner == 1`): a row is contiguous. **Tiled schedule** (`inner > 1`): a row is
  strided by `inner`, and neighbouring rows are contiguous with each other.
- **Family**: one parameterized kernel family per backend, `SoftmaxRow` or `NormRow`, with its forward and
  backward entries. **Stage**: an optional elementwise prologue or epilogue that trace folds into a family
  call.

## 1. Step 3: row families with dependent reductions

### 1.1 Scope and the two families

The six row-family ops are two parameterized families, not a general row-program VM (issue design
principles):

| Family | Parameters (code-affecting) | Runtime parameters | Entries |
|---|---|---|---|
| `SoftmaxRow` | `log`, `masked`, mask layout class, schedule | sizes, pointers | `forward`, `vjp` |
| `NormRow` | `center` (layer_norm) / not (rms_norm), `has_weight`, `has_bias`, `emit_stats`, schedule | `eps`, sizes, pointers | `forward`, `vjp_input`, `vjp_params` |

`softmax`, `log_softmax`, `masked_softmax` and `masked_log_softmax` are `SoftmaxRow { log, masked }`;
`layer_norm` is `NormRow { center: true, .. }` and `rms_norm` is `NormRow { center: false, .. }` (with
`bias`, which `composite.rs` accepts for `rms_norm` and `strided-nn` 0.18.0 does not).

Order of work (issue Step 3): the softmax family first — standalone in `strided-nn`, then through the
direct API, eager and trace, compared with today's axis-0 `softmax_read` path on correctness, allocations
and paired timings — then `layer_norm` and `rms_norm`.

### 1.2 The dependent reductions, written as passes

Both families have a second reduction that depends on the first. Written in `composite.rs` order
(`softmax_impl` at `composite.rs:712`, `layer_norm` at `:996`, `rms_norm` at `:1058`):

**SoftmaxRow forward** (masked entries are read as `-inf` before anything else):

```text
R1  m      = max_j x'[j]                       NaN-propagating
    m'     = max(m, lowest_finite)             all-masked / all -inf row keeps x' - m' = -inf
E1  s[j]   = x'[j] - m'
R2  sum    = sum_j exp(s[j])
    sum'   = max(sum, min_positive_normal)     all-masked row: y = 0, log y = -inf, finite VJP
E2  y[j]   = exp(s[j]) / sum'                  (log = false)
    y[j]   = s[j] - log(sum')                  (log = true)
```

**NormRow forward:**

```text
R1  mean   = sum_j x[j] / n                    (center only)
E1  c[j]   = x[j] - mean                       (center; rms: c = x)
R2  var    = sum_j c[j]^2 / n
    inv    = rsqrt(var + eps)                  inv_std / inv_rms
E2  y[j]   = c[j] * inv [* w[j]] [+ b[j]]
```

`rms_norm` has only one dependent level (R2 over `x`), which is why it is the cheapest op in the published
table; `layer_norm` and every softmax variant have two.

### 1.3 Retain vs recompute

What a family keeps between its passes, and what it hands to the backward pass:

**Within a forward call.** A row is either *retained* on chip between R1, R2 and E2, or *re-read*.

- Retained (the row fits the on-chip budget, §1.4): every pass after the first reads registers, shared
  memory or the per-core cache, so the call reads `x` once and writes `y` once. This is the PyTorch
  per-op target.
- Re-read (the row exceeds the budget): R1, R2 and E2 each read the row again from the next memory level.
  `exp(s[j])` is **recomputed** in E2 rather than stored, except where the output buffer itself is the
  staging area (today's `strided-nn` axis-0 kernel writes `exp` into the output, sums the output and
  scales it in place; that is kept, because it needs no extra full-size buffer).
- `s[j]` and `c[j]` are never materialized as a full-size intermediate; they are recomputed from `x` and
  the row statistic in the pass that needs them.

**Across forward and backward (residuals).** A family never saves a full-size intermediate other than
its output; every forward input read by backward (`mask`, `x`, and `weight` when present) is declared
in the op's `ResidualSpec` so `tenferro-ad`'s `residual_audit` accepts the derived fragment. The
residuals are those of issue Step 4:

| Op | Saved | Recomputed in backward |
|---|---|---|
| softmax | `y` | nothing: `dx = y * (dy - sum(y * dy))` |
| masked_softmax | `y`, `mask` | nothing: `dx = y * (dy - sum(y * dy))` (masked entries per §1.5 / D2e) |
| log_softmax | `y` | `exp(y)` per element, in the same pass: `dx = dy - exp(y) * sum(dy)` |
| masked_log_softmax | `y`, `mask` | `exp(y)` per element, in the same pass: `dx = dy - exp(y) * sum(dy)` (masked entries per §1.5 / D2e) |
| layer_norm | `x`, `weight` (when present), `mean`, `inv_std` (the last two are `rows` long) | `xhat = (x - mean) * inv_std` per element |
| rms_norm | `x`, `weight` (when present), `inv_rms` | `xhat = x * inv_rms` per element |

`NormRow { emit_stats: true }` writes `mean` / `inv_std` / `inv_rms` as extra outputs of the forward call.
They are row-sized (`inner * outer` elements), so emitting them costs nothing measurable; standalone
untracked calls pass `emit_stats: false`. The log-softmax backward deliberately does not save
`logsumexp`: `exp(y)` is one transcendental per element in a pass that is bandwidth-bound, and saving
`y` (plus `mask` when masked) keeps the residual set identical to softmax's.

### 1.4 Long-row policy

A row is **short** when one task can hold it on chip for all of its passes, **long** otherwise. The
threshold depends only on the shape, the dtype and a per-backend constant, never on the thread count or
the device's SM count, so the summation order of a given shape is fixed (§1.6).

| | Short row | Long row |
|---|---|---|
| CPU threshold | `axis_len * size_of::<T>()` fits the per-task cache budget (`GROUP_BYTES` = 32 KiB for the contiguous kernel today; `BLOCK_BYTES` = 2 MiB per column block for the tiled one, which `SoftmaxRow`'s own tiled kernel never cuts below 8 KiB of a row for cache reasons) | above it |
| CPU passes | one read of `x`, one write of `y` from memory; inner passes hit cache | exact multi-pass, reported as such: for `SoftmaxRow { log: false }`, R1 reads `x`, E1+R2 reads `x` and writes `exp` into `y`, E2 rescales `y` in place (three memory passes); for `SoftmaxRow { log: true }`, R1 reads `x`, E1+R2 reads `x` to sum `exp(s[j])`, and E2 writes `s[j] - log(sum')` by staging `s[j]` in `y` or re-reading `x`; `NormRow` has no `exp` pass (`layer_norm` runs R1, R2, E2; `rms_norm` runs R2, E2). No online recurrence on CPU (it would change rounding against the existing `strided-nn` guarantees) |
| CUDA threshold | contiguous: row fits one warp's registers (indicative: `axis_len <= 1024`) or one block's registers + shared memory (indicative: `axis_len * size <= 32 KiB`). Tiled: always "short" along `inner`, because each thread owns a column | contiguous rows above the block budget |
| CUDA passes | one read, one write | online recurrence: one read computing `(m, sum)` with Milakov–Gimelshein rescaling (softmax) or Welford/Chan merges (layer_norm; rms_norm needs only a sum of squares), then one read + one write for E2 |

**Chunking of a single long row.** When `outer * inner` is too small to fill the thread budget (one
very long row is the extreme case), a row is split into fixed chunks of `ROW_CHUNK` elements
(indicative: 16 Ki), each producing a partial statistic (`(m, sum)` for softmax, `(count, mean, M2)` or
`sum_sq` for norms), merged in ascending chunk order. Chunking is decided by the shape alone: a long row is
always reduced chunk by chunk, at every thread count, so splitting it across threads never changes its
bits.

**Scratch.** CPU: per-task row-block scratch as today (`3 * block` elements per task for tiled softmax,
`group` for contiguous), plus `chunks * stats_width` elements for split long rows, all from the caller
(§2.4). CUDA: split long rows write partials to a `[rows, chunks, stats_width]` device buffer from the
engine's caching allocator, consumed by a second launch (`RowCombine`) that also writes E2. That second
launch is the only case where a family call takes two launches; launch and pass counts are reported for
it.

### 1.5 Masks

- Contract and current `composite.rs` behaviour (`composite.rs:701-711`, `:777-781`, `:785`): `masked_*`
  reads a masked-out entry as `-inf` — its forward is `0` / `-inf`, and its gradient is exactly `0` even
  when the masked input `x` itself is `NaN` or infinite; a fully masked row gives `0` / `-inf` and a zero
  gradient. That policy names only the masked input `x`, not `dy`. Because `composite.rs` does not re-mask
  its output (`masked_log_softmax` at `:777-781`, `masked_softmax` at `:785`), AD differs when `dy` is
  nonzero or non-finite at a masked entry: for `masked_log_softmax`, AD computes `d_log_sum = -sum(dy)`
  over *all* entries (causing an `O(1)` difference on unmasked entries relative to summing unmasked
  entries only for any nonzero masked `dy`); for `masked_softmax`, an `Inf`/`NaN` `dy` at a masked entry
  produces `dy * exp = NaN` and poisons the whole row. **D2e is decided as (a)**: `composite.rs`
  (`softmax_impl`) now re-masks the output of `masked_softmax` / `masked_log_softmax` with a `select`,
  so a masked entry is always `0` / `-inf` and the select's VJP drops `dy` there; AD then sums `dy` over
  kept entries only and agrees with the family VJP (pinned by
  `masked_softmax_ad_ignores_masked_cotangent_and_matches_row_vjp`).
- Representation: the mask is the caller's `Bool` buffer (one byte per element, `0` = masked out) plus
  layout metadata; it is never materialized to `x`'s shape. Right-aligned broadcasting maps to
  `offset(i, j, o) = inner_map(i) + j * axis_stride + outer_map(o)`, where each map is either `Linear(stride)`
  (a compact group or a fully broadcast one, stride `0`) or `Table(&[usize])` (a group with some broadcast
  dimensions inside it; the adapter builds the table once per call in pooled scratch, `inner` or `outer`
  entries). `axis_stride` is `0` when the mask broadcasts along the axis.
- Forward: R1 reads `x'[j] = mask ? x[j] : -inf`, so a masked `NaN` never reaches `max`.
- Backward (**D2e(a)**, decided: C re-masks outputs): `dx[j] = mask ? f(y[j], dy[j], dot) : 0` with `dot`
  summed only over unmasked entries and the zero written by the select rather than `0 * dy` (which is
  `NaN` for an infinite `dy`). This is `strided-nn` divergence 9.
- The mask is a kernel input, not a fused value: on CUDA it is a byte pointer of the row plan (§3.2), so the
  `t4a-cuda-kernels` invariant that a fusion mask is never a live-out is untouched.
- Target: each masked variant within 1.2x of its unmasked variant at the same shape (issue Goal). The mask
  read is one byte per element against four or eight for `x`, so the target is met if the mask read does
  not break vectorization; `Linear(0)` along the axis (a per-row mask flag) is the fast case.

### 1.6 Numerical contract

Closed by issue Decision 2: folded elementwise stages are bit-identical to the per-instruction path; the
CPU families keep `strided-nn`'s bitwise invariance across thread counts (and across SIMD levels for
`NormRow`, which uses eight fixed lane accumulators; `SoftmaxRow` reduces across the runtime SIMD width in
`softmax_axis0_f32` and contiguous `softmax_vjp_axis_{f32,f64}` and is therefore thread-count invariant
but not SIMD-level invariant) and so satisfy `Determinism::Reproducible` on a given SIMD target;
documented dtype tolerances apply only to the CUDA online recurrences, and `Reproducible` there selects a
fixed reduction order. Special values are preserved exactly everywhere.

What this section adds is the list of places where `strided-nn` 0.18.0 and `composite.rs` disagree today,
and which side moves. One line each; "SN" is `strided-nn`, "C" is `composite.rs`, "A" is the tenferro CPU
adapter.

| # | Divergence at the pinned versions | Moves |
|---|---|---|
| 1 | `tenferro-cpu/src/softmax.rs` declines `axis != 0` (`Ok(None)`, composite runs) instead of calling `softmax_axis` | A |
| 2 | A allocates `vec![0.0; scratch_len]` per call | A (pooled scratch) and SN (accept uninitialized scratch, §2.4) |
| 3 | SN `activation` evaluates `1 / (1 + exp(-x))`: f64 `x` in `[-745, -710]` flushes to `0` instead of the subnormal tail C and `elem-simd-math` keep | SN: standalone activations consolidate on `elem-simd-math` |
| 4 | SN `silu` cached derivative is `NaN` at `x = -inf` | SN: derivative follows what C's AD gives, pinned by a test (C's forward is already `NaN` at `-inf`) |
| 5 | SN `norm` reduces contiguous rows only (`inner == 1`) | SN: add the tiled schedule |
| 6 | SN `rms_norm` has no `bias` | SN: `NormRow { has_bias }` for both norms |
| 7 | SN `norm` returns `EmptyWidth` for `axis_len == 0`; C returns an empty tensor | SN: a zero-element call is an `Ok` no-op (as `softmax_axis` already treats it); A also short-circuits |
| 8 | SN `max` (`simd.rs`, `softmax_axis/lanes.rs`) uses `f64::max` / `vmaxps`, which can drop a `NaN` | SN: NaN-propagating max |
| 9 | Masked VJP: C gives exact `0` at masked entries for `NaN`/`Inf` in `x`, but does not re-mask outputs (`masked_log_softmax` AD sums `dy` over all entries; `masked_softmax` AD poisons the row on `NaN`/`Inf` `dy` at a masked entry); SN has no masked VJP | **D2e(a), decided**: C re-masks the outputs of `masked_softmax` / `masked_log_softmax` (done); SN implements the §1.5 unmasked-only `dot` + select-zero VJP (`strided-nn` 0.19 `row::softmax_row_vjp`; the in-tree CPU kernel already does) |
| 10 | SN has no `log_softmax`; C computes `s - log(sum')` | SN: `log` flag in C's order |
| 11 | Norm scaling: C multiplies by `1/n` (`scale_by`, `composite.rs:1010`, `:1074`); SN divides by `n`; `reduce_mean` in C divides (`:671`). Differs by up to 1 ulp when `1/n` is inexact | **Open (D2b)**; recommendation: C moves to division |
| 12 | Summation order: C uses the backend's `Sum` order; SN uses eight fixed lane accumulators (norms), source order (f64 forward softmax, tiled softmax) or runtime SIMD lane order (f32 contiguous forward softmax and contiguous `f32`/`f64` softmax VJP) | Neither: CPU outputs are compared with C under a tolerance for finite values (**D2a**); `SoftmaxRow` stays thread-count invariant rather than SIMD-level invariant |
| 13 | `rsqrt`: C's CPU `Rsqrt` is `1 / sqrt(x)` (as SN); C's CUDA `Rsqrt` is the device `rsqrt()` (`t4a_cuda_rsqrt`), not correctly rounded | Neither: the CUDA family evaluates `inv` through the same `t4a_cuda_rsqrt` helper |
| 14 | Affine order: both compute `((x - mean) * inv) * w + b` without contraction | Neither; the CUDA families compile with `--fmad=false` to keep it |

Backward numerics: the families' VJPs are the closed forms of §1.3. They cannot be bit-identical to the AD
graph of the composite (which, for instance, sends a rounding-level gradient through `max`, whose exact
derivative contribution is zero), so gradients are compared with C's AD under the same tolerance as
forward values, with exact agreement on special values: masked entries (exact `0` for `NaN`/`Inf` in `x`;
masked `dy` scope per **D2e**), all-masked rows, all-`-inf` rows, participating `NaN` / `+inf`, empty
axes (issue Step 3 test list). One case to pin with a test before
implementation: for an unmasked all-`-inf` softmax row, the family returns `dx = 0`, while C's AD
computes `exp * (dy / min_positive)` with `exp = 0`, which by static reading becomes `NaN` once
`dy / min_positive` overflows (`|dy|` above about 4 in f64). C's documentation promises a finite gradient
there; see D2c.

### 1.7 AD, including reductions over other axes

- **Node identity.** Each op is one semantic op (Decision 1) with a `ResidualSpec` from §1.3 — declaring
  every forward output and input that backward reads (`y`, plus `mask` for `masked_*`; `x`, `weight` when
  present, and the emitted row stats for the norms) so `tenferro-ad`'s `residual_audit` accepts the
  derived fragment — and a `linearize` / transpose rule. Tracked eager records that node;
  `backward_by_variants` derives one fragment per op that calls the family's backward entries.
- **First order.** The VJP of `SoftmaxRow` is one row reduction on the forward axis (`dot` or `sum(dy)`)
  followed by an elementwise pass: the same two schedules, the same long-row policy. `NormRow::vjp_input`
  centers the corrected cotangent `g_c = g - xhat * mean(g * xhat)`; the CPU kernel accumulates
  `mean(g)`, `mean(g * xhat)` and `mean(xhat)` in one row pass and forms `mean(g_c) = mean(g) - mean(xhat) *
  mean(g * xhat)` (RMSNorm needs only `mean(g * xhat)`).
- **Reductions over the other axes.** `dweight` and `dbias` of both norms reduce over every axis
  *except* the forward axis: in `[inner, axis_len, outer]` terms, over `i` and `o` for each `j`. This is
  `NormRow::vjp_params`, not a row reduction:
  - Contiguous schedule: today's `strided-nn` scheme — fixed 128-row chunks into caller scratch, chunks
    summed in ascending order — deterministic across thread counts.
  - Tiled schedule: for fixed `(j, o)` the `i` run is contiguous, so a lane reduction over `i` (fixed lane
    order) feeds the same fixed-chunk scheme over `o`.
  - CUDA: per-block partials over a fixed chunking of `(i, o)`, then a combine launch in ascending chunk
    order; the same `Reproducible` rule as §1.4.
  - Recommended (not required): `vjp_input` and `vjp_params` share one pass over `x` and `dy`, writing
    `dx` and the per-chunk partials, followed by the small combine. Today they are separate calls, so the
    backward reads `x` and `dy` twice; the fused form is a `strided-nn` entry with both outputs and is
    adopted only if Step 3's paired timing shows the second read matters.
- **A user reduction over another axis downstream** (for example `sum(softmax(x, axis=0), axis=1)`) is
  ordinary AD: the transpose of that reduction is a broadcast that becomes the family VJP's `dy`. A
  broadcast `dy` is a stride-0 view; the adapter passes it as layout metadata where the family accepts it
  (`Linear(0)` per group, as for masks) and materializes it once otherwise.
- **Higher derivatives.** The `linearize` rule of each op is written in core primitives (the closed-form
  JVP: for softmax `dy = y * (dx - sum(y * dx))`, for log_softmax `dy = dx - sum(exp(y) * dx)`, for the
  norms the standard expressions in `xhat`), so second and higher derivatives differentiate primitives
  whose rules already exist. The *first-order* backward in eager and in trace calls the family entry; a
  test asserts that the family VJP and the transpose of the primitive `linearize` rule agree within the
  §1.6 tolerance. Because the softmax Jacobian is symmetric, the family's `vjp` entry also evaluates the
  softmax JVP (with the tangent as `dy`); the log-softmax JVP and VJP differ and are not shared.

### 1.8 Layout, views and specialization

- Permuted views of compact storage map to `[inner, axis_len, outer]` on the underlying buffer with a
  remapped axis and no staging copy (issue Step 3). Any other view is materialized once into pooled
  storage by the adapter; the family itself takes only `[inner, axis_len, outer]` slices.
- Specialization key (CUDA compiled plans, CPU monomorphization): family, dtype, schedule, `log`,
  `masked` and the mask map classes, `center`, `has_weight`, `has_bias`, `emit_stats`, short/long class
  and the prologue/epilogue plans. Dynamic: `eps`, `inner`, `axis_len`, `outer`, pointers, chunk count.
  Equivalent calls from the direct API, eager and trace produce the same key and share one compiled plan.

### 1.9 Trace composition

Each family takes an optional elementwise prologue (applied to `x` as it is read in R1 and re-applied,
not stored, in later passes) and an optional epilogue (applied to `y` before it is written), generalizing
the split of `strided-nn/src/norm_silu.rs`. Trace fills them from adjacent elementwise regions;
standalone calls pass none. A prologue is recomputed in every pass that reads `x`, so it is admitted only
when it has a single row input and no reduction; a region that would need its own reduction stays a
separate region. Folded stages are bit-identical to the per-instruction path (CPU: the stage evaluates
each instruction as its per-instruction kernel does, as `norm_silu.rs` proves; CUDA: `--fmad=false`).
Step 3 acceptance uses a bias-free producer and consumer; rank-1 bias broadcasting is a follow-up.

## 2. The `strided-nn` CPU API

### 2.1 Boundary

`strided-nn` takes buffers and layout metadata only — slices, `AxisShape`, mask maps, an explicit
`Exec` token, caller scratch — and returns `Result<(), SoftmaxError | NormError>` before touching any
output. It contains no tenferro types: no `Tensor`, `TensorRead`, `DType`, graph, runtime or AD type.
Tenferro keeps validation order, dtype dispatch, view resolution, pooled storage and placement.

### 2.2 Shape of the API

Indicative signatures; names are settled in the `strided-nn` PR. Entries are generic over a sealed
`RowFloat` trait implemented for `f32` and `f64`, instead of the macro-generated `_f32` / `_f64` pairs of
0.18.0. The 0.18.0 entries (`softmax_axis0_*`, `softmax_axis_*`, `norm::*`, `norm_silu::*`) become thin
wrappers over the families and are removed once tenferro no longer calls them (completion criterion).

```rust
pub struct SoftmaxRow { pub log: bool }               // masked = mask.is_some()
pub struct NormRow { pub center: bool }               // weight/bias presence = Option<&[T]>

pub struct MaskRef<'a> {
    pub data: &'a [u8],                               // 0 = masked out
    pub inner: Map<'a>, pub axis_stride: usize, pub outer: Map<'a>,
}
pub enum Map<'a> { Linear(usize), Table(&'a [usize]) }

pub struct Stages<'a, T> {                            // §1.9; both None when standalone
    pub prologue: Option<&'a dyn ChunkStage<T>>,
    pub epilogue: Option<&'a dyn ChunkStage<T>>,
}

pub fn softmax_row_forward<T: RowFloat>(
    spec: SoftmaxRow, shape: AxisShape, x: &[T], mask: Option<MaskRef<'_>>,
    y: &mut [MaybeUninit<T>], stages: Stages<'_, T>,
    scratch: &mut [MaybeUninit<T>], exec: Exec<'_>,
) -> Result<(), SoftmaxError>;

pub fn softmax_row_vjp<T: RowFloat>(
    spec: SoftmaxRow, shape: AxisShape, y: &[T], mask: Option<MaskRef<'_>>, dy: &[T],
    dx: &mut [MaybeUninit<T>], scratch: &mut [MaybeUninit<T>], exec: Exec<'_>,
) -> Result<(), SoftmaxError>;

pub struct NormStats<'a, T> { pub mean: Option<&'a mut [T]>, pub inv: &'a mut [T] }

pub fn norm_row_forward<T: RowFloat>(
    spec: NormRow, shape: AxisShape, eps: T, x: &[T],
    weight: Option<&[T]>, bias: Option<&[T]>, y: &mut [MaybeUninit<T>],
    stats: Option<NormStats<'_, T>>, stages: Stages<'_, T>,
    scratch: &mut [MaybeUninit<T>], exec: Exec<'_>,
) -> Result<(), NormError>;

pub fn norm_row_vjp_input<T: RowFloat>(/* shape, x, mean?, inv, weight?, dy, dx, scratch, exec */);
pub fn norm_row_vjp_params<T: RowFloat>(/* shape, x, mean?, inv, dy, dweight?, dbias?, scratch, exec */);

pub fn softmax_row_scratch_len<T>(spec: SoftmaxRow, shape: AxisShape, entry: Entry, budget: usize) -> usize;
pub fn norm_row_scratch_len<T>(spec: NormRow, shape: AxisShape, entry: Entry, budget: usize) -> usize;
```

`ChunkStage<T>` is a `strided-nn` trait (evaluate an elementwise program over one chunk of a row in
scratch). Trace implements it with `strided-fused`'s compiled chunk program, which already lives in
`strided-rs` and carries no tenferro type; standalone callers pass `None`.

### 2.3 Activations

Standalone activations do not get a `strided-nn` family. Their arithmetic is `elem-simd-math` (one vector
pass per element, overflow-free sigmoid, subnormal tail kept), called from tenferro's
`tenferro-cpu/src/activation.rs` exactly as today. `strided_nn::activation` is reduced to the epilogue
that `norm_silu` folds, rewritten over `elem-simd-math`'s `sigmoid` / `silu` (divergences 3 and 4), so
CPU has one activation implementation. Whether `strided-fused` regions can replace the dedicated
activation kernels is a Step 1 measurement (16 Ki-element fusion floor, chunked replay cost), not a
decision made here.

### 2.4 Scratch and work splitting

- **Scratch is explicit and uninitialized.** Every entry reports its need through `*_scratch_len(spec,
  shape, entry, budget)` and takes `&mut [MaybeUninit<T>]`; the family writes scratch before it reads it,
  so the caller never zero-fills. The tenferro adapter takes the buffer from the `CpuEngine` buffer pool
  (divergence 2) and returns it after the call.
- **Work splitting stays inside the caller's budget.** The entry decides its task count on the calling
  thread from the shape and `exec.budget()` and fans out only through `exec`; it creates no pool and never
  sizes work from an ambient registry (the existing `strided-nn` contract). Units:
  - contiguous: whole cache-sized groups of rows;
  - tiled: `(outer slab, column block)` pairs, the column block narrowed so the call has about `budget`
    units but never below 512 bytes of a row (today's `softmax_axis` rule);
  - long rows: fixed `ROW_CHUNK` chunks (§1.4), whose partials combine in ascending order;
  - `vjp_params`: fixed 128-row (or 128-`o`) chunks, combined in ascending order.
- **Determinism.** A row's reduction order depends on the shape (and, for contiguous `SoftmaxRow`
  reductions that fold across the runtime SIMD width, the active SIMD level), never on the thread budget:
  the budget changes how many units run at once, never what a unit sums. Results are bitwise identical
  across thread counts for both families (matching the `strided-nn` 0.18.0 README guarantee, extended to
  the new entries and tested the same way), and also across SIMD levels for `NormRow` (eight fixed lane
  accumulators); `SoftmaxRow` is thread-count invariant but not SIMD-level invariant.
- Evidence that this matters: the published CPU rows are flat between 4 and 8 threads while PyTorch
  improves (issue Evidence). The first `strided-nn` milestone reports its thread scaling at the Step 1
  shapes.

### 2.5 One thin adapter for the three entry points

```text
direct API (api/body.rs) ─┐
eager (EagerSession)      ├─> Engine row hook ──> tenferro-cpu nn adapter ──> strided-nn family
trace executor instruction┘        (CPU)          (view → AxisShape, mask maps,
                                                   pooled output + scratch, Exec)
```

- Validation happens before the hook, in one order on all three paths: `ensure_runtime`, dtype, axis,
  mask / affine / `eps` (issue Step 4; #3140 for the softmax gap).
- The hook replaces `softmax_read` for the row ops (the five `ActivationOp` activations are not row
  ops; they already reach one backend method, `TensorAnalytic::activation_read`, from all three entry
  points, see [Implemented mapping](#implemented-mapping)): one backend method per family (taking the op descriptor, inputs and optional stats outputs), so
  a call from any entry point reaches the same adapter function. The trace instruction passes stages
  when the planner folded them; direct and eager pass none.
- The adapter is the only CPU code that knows both tenferro and `strided-nn` types. It resolves the view
  (compact or permuted-compact → `AxisShape` with a remapped axis; anything else materialized once),
  builds mask maps, allocates the pooled output and scratch, and calls the family with the operation's
  placement token.
- Tests assert reachability, not only parity (completion criterion): a per-thread hook counter, like the
  existing broadcast-route observation in `composite.rs`, records which implementation each call ran, and
  each entry point's test asserts the family path for every supported case.

## 3. CUDA: the Step 2 activation splice and the Step 3 kernel additions

### 3.1 Step 2: one producer for standalone and folded activations

Today `cuda/structural/activation.rs` builds a complete `FusionPlan` per activation (`activation_plan`,
`build_plan`), always over `Input(0)` with the result as the only output; `cuda/structural/elementwise_region.rs`
translates planner regions (`fusion_plan`) and has no activation instruction. The change:

1. **Fragment constructor.** `activation.rs` exposes
   `activation_fragment(op, operand: FusionOperand, base: u32) -> (Vec<FusionInstruction>, FusionOperand)`:
   the rows of today's `sigmoid_rows`, `silu`, `softplus`, `gelu` and `gelu_tanh` plans with `Input(0)`
   replaced by `operand` and every `Value(k)` renumbered to `Value(base + k)`, returning the operand that
   holds the result. `activation_plan(op, dtype)` becomes `activation_fragment(op, Input(0), 0)` wrapped
   in a one-input, one-output plan. There is no second copy of any formula.
2. **Region vocabulary.** The trace records the activation as one semantic op (Decision 3). Its executor
   instruction is elementwise for the planner, so it joins an adjacent region; the region plan carries it
   as one instruction (`ElementwiseFusionOp::Activation(ActivationOp)` or an equivalent tag in
   `tenferro-core-ops`' `define_elementwise_fusion_op!`).
3. **Splice.** `fusion_plan` expands that instruction with `activation_fragment(op, input_operand,
   instructions.len())` and records the returned operand as the instruction's value. The fragment's
   compare result is consumed only by its own `Select` rows and is never named by any later instruction or
   output, so no mask becomes a live-out and the kernel crate's invariant (`fusion.rs`: a mask "can never
   be a live-out") holds without change. Constants are `FusionOperand::Const` inside the fragment, so the
   `BroadcastInDim` input-view decline that splits today's decomposed gelu does not arise.
4. **Bit identity.** The spliced rows are the standalone rows, emitted through the same `abi.cuh`
   helpers with the same `--fmad=false` options, so for every element the folded result equals the
   standalone kernel's bit for bit (for non-NaN inputs; a NaN stays NaN). Tests: for each activation and
   dtype, a region `producer → activation → consumer` against the standalone activation fed the
   producer's per-instruction output, compared bitwise, plus a launch-count test (one launch for the
   region).
5. **Other backends.** The CPU fused path (`tenferro-cpu-fused`) declines the new instruction until Step 1
   shows CPU folding matters (issue Step 2); a declined region runs the activation through its per-op
   kernel, which is the same result.
6. **Cache.** Spliced regions live in `FusedRegionKernels`, whose `REGION_CAPACITY = 8` and missing
   bound/`clear`/stats are fixed before Step 3 (issue Cross-cutting); `FusedActivationKernels` keeps its
   fixed ten slots for the standalone plans.

### 3.2 Step 3: what `t4a-cuda-kernels` must add

The device code of both families lives in `t4a-cuda-kernels` (Ownership): tenferro's `cuda/launch.rs`
only composes catalogue sources, and the 0.5.1 catalogue has no softmax or norm entry (`Entry` has
`Reduce` / `ReducePartials` and the elementwise set). Needed there:

- **A row-plan emitter beside the fusion emitter** (recommended over a fixed set of entries; see D3):
  `RowPlan { family, dtype, schedule, flags, mask_maps, prologue, epilogue, reproducible }` →
  `emit_row(plan)` → source, manifest and artifact key, exactly as `emit_fusion` does for `FusionPlan`.
  `family` is `Softmax { log, masked }` or `Norm { center, has_weight, has_bias, emit_stats }`;
  `prologue` / `epilogue` are `FusionPlan` fragments rendered through the same helpers, so a folded stage
  is bit-identical to its standalone region. The standalone families are `emit_row` with no stages, so
  there is one producer per family.
- **Entries** (emitted or catalogued, per D3): `softmax_row` forward and VJP; `norm_row` forward,
  `vjp_input` and `vjp_params`; `row_partials` / `row_combine` for split long rows; `params_combine` for
  the norm parameter gradients. Each in the contiguous and tiled schedule (§1.4; the tiled schedule
  assigns threads across `inner` so loads are coalesced).
- **Validation in the kernel crate.** A `plan_row` function (the crate stays the single source of
  validation, per the `cuda/launch.rs` header) checks shape, scratch size and parameter budget and returns
  the launch geometry.
- **Byte-mask operand.** The external `Bool` mask is a `u8` input of the row plan with its map
  descriptors, separate from `FusionOp`'s internal masks.
- **Helpers.** `t4a_cuda_rsqrt`, `t4a_cuda_exp`, `t4a_cuda_log` and `t4a_cuda_max` (which already
  NaN-propagates in 0.5.1 by delegating to `t4a_cuda_nan_max`) are reused so the per-element arithmetic
  matches the per-op entries.
- **ABI and release.** New entries and a new emitter change the C ABI: revision 17 → 18, released as a
  new minor version (indicatively 0.6.0). Here, the exact pin `t4a-cuda-kernels = { version = "=0.5.1" }`
  in the root `Cargo.toml` moves to the new exact version in one PR that also updates the pin comment
  and `docs/design/gpu-backend-design.md` (Dependency Source), and passes the hosted GPU gate. No
  `t4a-gpu-backend` (`t4a-cuda-runtime` `=0.1.2`) change is expected: split-row partials use the
  existing caching allocator; if one turns out to be needed it follows the same release path.
- **Order.** The kernel-crate PR and release land before the tenferro PR that uses them; the tenferro
  side keeps the composite as the fallback until the family passes its functional, numerical and
  performance checks (completion criterion).

## Implemented mapping

### Activation semantic ops (#3138 Step 2)

`sigmoid`, `silu`, `softplus`, `gelu` and `gelu_tanh` are core semantic ops, not composites.

| Concern | Where it lives |
|---|---|
| Op identity | One `PrimitiveOpKind` / `StdTensorOp` / `ElementwiseFusionOp` / `ExecOp` variant each in `tenferro-core-ops`' catalog (`Analytic`, same real float in and out). `StdTensorOp::activation` and `as_activation` map to and from `ActivationOp`. |
| Residuals | `sigmoid` keeps its input and its output (`ResidualSpec::input(0).with_output(0)`); the other four keep their input. |
| AD | `semantic_transform.rs` treats each as an analytic unary: JVP is coefficient × tangent and VJP is coefficient × cotangent. Sigmoid's coefficient is `y · sigmoid(-x)` from the saved output, which keeps the right tail (no `y(1-y)` cancellation). The other coefficients are written with `Sigmoid`, `Erf`, `Exp` and `Tanh` nodes. No `Compare`/`Select` appears in the gradient graph. |
| Backend entry | `TensorAnalytic::activation_read(op, input)`. Its default refuses with `Unsupported`, and it replaces `Engine::fused_activation_read`. |
| Direct, eager, trace | The direct API (`api/body.rs`) checks the dtype and calls `activation_read`. Eager (tracked and untracked) runs one `StdTensorOp::activation(op)` node. The traced methods record one node, and the trace executor (`exec/dispatch.rs`) calls `activation_read`. All three reach the same backend function; `activation_semantic_ops.rs` checks this with a per-thread kernel-entry counter and bitwise equality. |
| CPU | `tenferro-cpu/src/activation.rs` (elem-simd-math). `elem-simd-math` is no longer optional for `tenferro-cpu`. The fused CPU region (`tenferro-cpu-fused`) declines the five ops, so an activation inside a CPU chain runs its own kernel once (item 5 of §3.1). |
| CUDA | `activation_fragment(op, operand, base)` is the only producer of the rows. `activation_plan` wraps it as a standalone one-input, one-output plan. `elementwise_region.rs::fusion_plan` splices it into a region in place, so the region is still one launch. |
| XLA | `sigmoid` → `stablehlo.logistic`, `silu` → `x · logistic(x)`, `gelu_tanh` → the tanh formula with splat constants. `softplus` and `gelu` are refused explicitly (`UnsupportedOp`): `gelu` needs `chlo.erf`, which this lowering does not emit, and the stable `softplus` form is not decomposed by this lowering. |

Traced activations accept symbolic shapes, because they are single nodes. The composites in
`composite.rs` stay as the reference for tests and for the GPU parity checks.

### Fusion across the extension boundary and row stages (#3181 D4)

| Concern | Where it lives |
|---|---|
| Hook | `ExtensionOp::fusible_elementwise_body(dtype)` (`tenferro-internal-ops/src/ext_op.rs`), default `None`; spec `docs/spec/extension-op.md` §4 "Fusible elementwise body". |
| Splice | `segment.rs`: an extension with a well-formed single-output body joins the elementwise run, and `build_elementwise_fusion_plan` appends its body. The prepared executor's regions (`runtime/machinery/region.rs`) pick it up unchanged. |
| Standalone kernel | `tenferro_runtime::extension::execute_fusible_body` (`fusible_body.rs`) runs the same body through the same backend entry, so standalone and spliced results are bit-identical (`tests/integration/extension_fusible_body.rs`). |
| Row stages | `row_stages.rs`: `select_row_stages` picks the unary elementwise prologue/epilogue (core ops or bodies) around a row instruction, with the keep-separate check in `UseCounts::only_read_by_next`; `PreparedRowExecutor` applies them around a `RowKernel`. Until the `strided-nn` families take a `ChunkStage` (§2.2), a stage runs as its own elementwise program before or after the kernel; the row families of §1 wire it in M2. |

### XLA NN lowerings (#3183 M3)

Standard ops needed by the NN extension lowerings and the stable softmax now
lower in `tenferro-xla`: `Sub` to `stablehlo.subtract`, `Maximum` to
`stablehlo.maximum` (StableHLO's IEEE-754 maximum propagates NaN), and
`ReduceMax` to `stablehlo.reduce` with `stablehlo.maximum` and a dtype-width
`-inf` identity. Unmasked `softmax`/`log_softmax` lower through the existing
`BroadcastInDim`/`Exp`/`ReduceSum`/`Div` plus these three ops; masked softmax
still needs `Compare`/`Select`. Out-of-tree NN extensions provide their own
`ExtensionOp::lower_to_standard_ops` (in `tenferro-nn`).

### `Softmax` and `SoftmaxVjp` semantic ops (#3138 M2)

`softmax`, `log_softmax`, `masked_softmax` and `masked_log_softmax` are one core semantic op, and
its row VJP is another. No surface expands them into primitive nodes any more; execution still runs
the primitive composite where the engine has no row kernel (CUDA, and CPU without `nn`).

| Concern | Where it lives |
|---|---|
| Op identity | `Softmax { axis, log, masked }` (inputs `x[, mask]`) and `SoftmaxVjp { axis, log, masked }` (inputs `y, dy[, mask]`) in `tenferro-core-ops`' catalog, `StdTensorOp`, `CoreSemanticOp` and `ExecOp`. The mask operand keeps its own broadcastable shape in the node. |
| Residuals | `Softmax` keeps its output, plus the mask when masked, and never `x` (§1.3). `SoftmaxVjp` keeps all its inputs. |
| AD | `tenferro-ad/src/semantic_transform/core_softmax.rs`. The VJP of `Softmax` is one `SoftmaxVjp` node. The softmax JVP is the same node with the tangent as `dy` (§1.7: the Jacobian is symmetric). The log-softmax JVP and both derivatives of `SoftmaxVjp` are core primitives plus `SoftmaxVjp`, so higher orders are covered. Masked entries read their tangent or cotangent as `0` through `Select`, never `0 * value`. |
| Backend entries | `Engine::softmax_row_read` and `Engine::softmax_row_vjp_read`, `Ok(None)` by default. `composite::softmax_row_read` and `composite::softmax_row_vjp_read` try the kernel and run the primitive composite when the engine declines. |
| Direct, eager, trace | All reach those two functions: the direct API from `api/body.rs`, tracked and untracked eager from `tenferro-ad`, the trace executor from `exec/dispatch.rs`. `softmax_semantic_ops.rs` checks it with the per-thread kernel-entry counters. |
| CUDA | No kernel is wired, so both ops run the composite. |
| XLA | The unmasked ops lower to standard ops. The masked ones are refused: their `Bool` mask is an unsupported dtype. |
| `strided-nn` | Every `f64` forward (short and long, contiguous and tiled, plain, log, and masked), every `f32` long-row forward (all four forms), and every `f32` short-row `log` and `masked` forward runs `strided_nn::row::softmax_row_forward`. The row kernel finalizes a row with one statistic, so a kept `NaN` or `+inf` would also turn the masked entries of its row into `NaN`; the adapter writes `0` / `-inf` back there. The short-row plain unmasked `f32` forward stays on `softmax_axis_f32`. Every softmax VJP (`f32` and `f64`, short and long, contiguous and tiled, all four forms) runs `strided_nn::row::softmax_row_vjp`. In `strided-nn` 0.19.7, `softmax_row_forward` / `softmax_row_vjp` run runtime `pulp` SIMD dispatch unconditionally, widen forward and VJP row sums to `f64`, and split long rows across threads at fixed `ROW_CHUNK_BYTES` boundaries with ascending partial merges; `tenferro-cpu/src/softmax.rs` keeps only the adapter and no in-tree softmax kernel remains. |
| Not yet | The chain kernel of §1.9, the rest of the `strided-nn` 0.19 family and CUDA `SoftmaxRow`. |

### `NormRow` semantic ops and the CPU kernel (#3138 M2)

`layer_norm` and `rms_norm` are one core semantic op with two row VJPs. No surface expands them into
primitive nodes any more; execution still runs the primitive composite where the engine has no row
kernel (CUDA, and CPU without `nn`).

| Concern | Where it lives |
|---|---|
| Op identity | `NormRow { axis, eps, center, weight, bias }` (inputs `x[, weight][, bias]`, outputs `y[, mean], inv`), `NormRowVjpInput { axis, center, weight }` (inputs `x, dy[, mean], inv[, weight]`) and `NormRowVjpParams { axis, center, weight, bias }` (inputs `x, dy[, mean], inv`, outputs `[dweight][, dbias]`). They are the first core ops with several outputs: eager records and the trace executor carry every output of the node, live or not. |
| Residuals | `NormRow` keeps `x`, `weight` when present and its statistics outputs, never `y` (§1.3). The two VJPs keep all their inputs. |
| AD | `tenferro-ad/src/semantic_transform/core_norm.rs`. The VJP is at most one `NormRowVjpInput` and one `NormRowVjpParams`, each only when its gradient is requested; a `bias` gradient alone is a plain sum of `dy`. The JVP and the derivatives of the two VJPs are core primitives, so higher orders are covered. |
| Backend entry | `Engine::norm_row_read(input, weight, bias, NormRowParams { axis, eps, center, emit_stats })` returns `NormRowForward { output, mean, inv }`; `Engine::norm_row_vjp_input_read` and `Engine::norm_row_vjp_params_read` take the saved statistics as `NormRowStats { mean, inv }`. All three are `#[doc(hidden)]` and default to `Ok(None)`. The statistics have the input shape with `axis` removed (the §2.3 `[inner * outer]` order). |
| Decline vs error | The forward declines (`Ok(None)`) every argument the composite rejects (non-real dtype, invalid axis or `eps`, mismatched affine parameters), so the composite's validation error is the only one the caller sees. The VJP hooks return typed validation errors for mismatched operands. |
| Direct, eager, trace | All reach `composite::{norm_row_read, norm_row_vjp_input_read, norm_row_vjp_params_read}`, which try the kernel and run the primitive composite when the engine declines. The direct API and untracked eager pass `emit_stats: false`. `norm_semantic_ops.rs` checks every surface with the per-thread kernel-entry counter. |
| CPU | `tenferro-cpu/src/norm_row.rs`. `inner == 1`: each row is reduced with eight fixed lane accumulators. `inner > 1`: the tiled softmax column-block split, accumulated in ascending axis order across the contiguous `inner` dimension. `vjp_params` sums fixed cells (a function of the shape) in ascending order, split across threads by cell or by parameter entry, and skips a gradient nobody requested. Task bodies run in one runtime SIMD dispatch with fixed lanes and no fused multiply-add. Every output is bitwise invariant across thread counts and SIMD levels. Statistics are written straight into the output buffers. Scaling is `/ n` (D2b); `inv = 1 / sqrt(var + eps)`; the affine is `((x - mean) * inv) * w + b`. |
| Long rows | §1.4: a contiguous row above 32 KiB is always reduced in 16 Ki-element chunks merged in ascending order, and so is a strided axis with `inner <= 2048`, in chunks of about 64 Ki elements. Tasks own single chunks when there are too few rows for the threads. The passes stay exact (no online recurrence), so a long row is read three times by layer norm and twice by RMS norm. |
| CUDA | No kernel is wired, so the three ops run the composite. |
| XLA | The three ops lower to standard ops. |
| Not yet | The `strided-nn` 0.19 family and its `ChunkStage` folding, and CUDA `NormRow`. |

## Open decisions

Each needs one answer; all can be answered in one message.

**D1. Eager placement after Step 3.** When and through what does eager reach the families?

- (a) As the issue reads: eager (tracked, untracked, AD) moves in Step 4, after both families are done
  on both backends.
- (b) Per family as it lands: untracked eager and the direct API switch to a family as soon as it passes
  its checks in Step 3 (CPU softmax first, through the hook of §2.5); tracked eager and eager AD follow in
  Step 4 with the semantic op and its `ResidualSpec`.
- (c) Eager runs a one-op trace program and so reaches the family through the trace executor.

*Recommendation: (b).* It exercises the library boundary early through both eager and trace (as the
review asked), retires `softmax_read` per family instead of in one late switch, and avoids (c)'s
per-call planning cost on the eager hot path.

**D2. Step 3 numeric-contract details.**

- (a) CPU comparison against `composite.rs`: bitwise, or tolerance for finite values with exact special
  values? Summation orders differ today (§1.6 row 12), so bitwise would mean changing C's `Sum` order or
  SN's. *Recommendation: tolerance for finite values (dtype-specific, fixed in Step 1 together with the
  activation tolerance), exact special values, and bitwise invariance within each family across thread
  counts (and across SIMD levels for `NormRow`; `SoftmaxRow` is thread-count invariant but not SIMD-level
  invariant).*
- (b) Norm scaling (§1.6 row 11): `composite.rs` moves from `* (1/n)` to `/ n`, or `strided-nn` moves to
  `* (1/n)`? *Recommendation: `composite.rs` moves to division — it matches `reduce_mean`, `strided-nn`
  and the more accurate rounding; the change is up to 1 ulp in the composite's own outputs.*
- (c) All-`-inf` unmasked softmax row with a large `|dy|` (§1.6, last paragraph): is the family's exact
  `0` the contract, with C's reference test pinned to it (fixing C if it does produce `NaN`)?
  *Recommendation: yes; it is what C's documentation already promises.*
- (d) CUDA tolerance and `Reproducible`: are fixed split counts from the shape (§1.4) the meaning of
  `Determinism::Reproducible` for the CUDA families, with `Fast` allowed to size splits from the SM count?
  *Recommendation: yes; the tolerance values are set in Step 1.*
- (e) Masked VJP and `dy` at masked entries (§1.5, §1.6 row 9): `composite.rs`'s policy (`:701-711`)
  covers `NaN`/`Inf` in the masked input `x` only, not in `dy`. Because `composite.rs` does not re-mask
  the outputs of `masked_log_softmax` (`:777-781`) or `masked_softmax` (`:785`), AD differs from §1.5's
  unmasked-only reduction whenever `dy` is nonzero (for `masked_log_softmax`, `d_log_sum = -sum(dy)` over
  all entries shifts unmasked gradients by `O(1)`) or `NaN`/`Inf` (for `masked_softmax`, `dy * exp = NaN`
  poisons the row) at a masked entry. This AD divergence is a contract decision rather than a bug in
  `composite.rs`. Owner decision between two options:
  - *Option (a) — C moves*: `composite.rs` re-masks the outputs of `masked_softmax` and
    `masked_log_softmax` so AD zeroes masked `dy` before reducing and agrees with §1.5's unmasked-only
    `dot` and select-zero VJP (both C and SN move in row 9).
  - *Option (b) — `composite.rs` stays*: `composite.rs` is unchanged, and §1.5, row 9 and the parity
    contract are narrowed to match C's current AD on masked `dy` (only SN moves in row 9).

  *Decided: (a)* (#3138); `composite.rs` re-masks in `softmax_impl`, see §1.5.

**D3. Form of the CUDA families in `t4a-cuda-kernels`.** (a) A row-plan emitter with prologue/epilogue
slots (§3.2), or (b) a fixed set of catalogued entries per flag combination, with trace folding added
later? *Recommendation: (a).* Trace folding needs an emitter anyway; with (b) the standalone entries and
the later folded kernels would be two producers of the same arithmetic, which the completion criterion
then has to delete.

## Related

- Tracking issue [#3138](https://github.com/tensor4all/tenferro-rs/issues/3138); #2971 (closed, rows
  carried by #3138), #2972 (CUDA elementwise regions, folded into #3138), #3045 (fused CUDA activations),
  #3140 (eager softmax skips `ensure_runtime`), tensor4all/tenferro-benchmark#626 (axis-specific cases).
- [gpu-backend-design.md](./gpu-backend-design.md) (kernel ownership, the fused activation, the
  dependency pins), [eager-ad-derivative-fragments.md](./eager-ad-derivative-fragments.md) (per-node
  derivative fragments).
