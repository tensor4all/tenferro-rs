# Session-Scoped BLAS-1 Primitives

## Status

Accepted design for issue #1713. Implementation requires an independent design-review verdict before code changes.

## Goal

Backend-session callers implement allocation-conscious Krylov iterations over `TensorRead` and caller-owned output storage without host loops, hidden transfers, full-vector algebra temporaries, or solver policy in tenferro.

## Session contract

Add object-safe default methods directly to `Engine`:

```rust
fn vdot_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor>;
fn norm_squared_read(&mut self, input: TensorRead<'_>) -> Result<Tensor>;
fn norm_read(&mut self, input: TensorRead<'_>) -> Result<Tensor>;
fn axpby_read_into_accum(
    &mut self,
    alpha: ContractionScalar,
    x: TensorRead<'_>,
    beta: ContractionScalar,
    y: TensorWrite<'_>,
) -> Result<()>;
fn scale_read_into(
    &mut self,
    alpha: ContractionScalar,
    x: TensorRead<'_>,
    y: TensorWrite<'_>,
) -> Result<()>;
```

Defaults return typed `Unsupported`. They never transfer, construct a CPU backend, or fall back. CPU backend/session implementations override these hooks. Other engines keep the default `Unsupported` until they implement them. No new operation-family crate or solver API is introduced.

`ContractionScalar` is reused rather than adding another scalar enum. `alpha` and `beta` must have the exact tensor dtype; callers represent real coefficients for complex vectors as complex values with zero imaginary part. Supported tensor dtypes are F32, F64, C32, and C64.

## Semantics and validation

Shared backend-neutral validation runs before allocation or destination mutation:

- `vdot_read`: identical dtype, shape, element count, and compatible placement; result is a rank-0 tensor of the input dtype; computes `sum(conj(lhs) * rhs)`.
- `norm_squared_read`: supported dtype and placement; result is rank-0 F32 for F32/C32 and F64 for F64/C64; computes the real nonnegative sum of squared magnitudes without `sqrt`.
- `norm_read`: supported dtype and placement; result is rank-0 F32 for F32/C32 and F64 for F64/C64; computes the scaled Euclidean norm `‖x‖₂` without intermediate overflow or underflow. Empty tensors return `0.0`, `NaN` propagates as `NaN`, and `±Inf` without `NaN` yields `+Inf`.
- `axpby_read_into_accum`: exact x/y shape, dtype, placement, scalar dtype, write-injective destination (compact, strided, or offset), and conservative x/y non-overlap. All failures occur before mutation. It computes `y <- alpha*x + beta*y` in one destination pass and deliberately reads the old destination, so `beta = 0` still propagates an old NaN.
- `scale_read_into`: the same shape, dtype, placement, scalar dtype, write-injective destination, and conservative x/y non-overlap rules. It computes `y <- alpha*x` without reading any destination element, so a NaN/Inf-filled destination is fully overwritten. All failures occur before mutation.

Any x/y storage overlap is rejected with the existing typed destination-overlap validation error. Supporting exact alias is unnecessary and would weaken the simple mutation proof. Empty tensors preserve the same contracts: dot/norm return zero and AXPBY is a validated no-op.

## CPU implementation

### VDOT

Reuse the existing optimized dot-general provider. Contract every axis, allocate one rank-0 output through the session buffer pool, and set `DotGeneralAccumulation::lhs_conj = true`. This consumes compact or strided reads through the provider's existing same-placement planning/materialization boundary and creates no full-vector conjugation temporary.

### Norm squared

Use `strided_kernel::reduce` directly over the input view with a squared-magnitude map and real addition identity. Dispatch dtype once. Execute under the owning `CpuExecutionContext`; no `conj(x)*x` tensor is created.

### Scaled Euclidean norm

Use `strided_kernel::reduce` directly over the input view with no full-size tensor temporary:

- For `F32` and `C32`, widen components to `f64`, sum squared magnitudes in `f64` (covering the entire normal and subnormal `f32` range without overflow or underflow), and cast `sqrt` back to `f32`.
- For `F64` and `C64`, reduce through Blue's three-bucket scaled accumulator (`sbig`, `smed`, `ssml`) as an associative monoid under componentwise addition, then recombine in the scaled domain so norms across the normal and subnormal `f64` range never overflow or underflow intermediate squares.

### Fused AXPBY

The dense path (`strided_kernel::axpby_accum`) stays for a compact column-major destination; it keeps a local compactness guard and still materializes a noncompact same-placement `x` view exactly once and reuses it.

When `y` is strided or offset, build a `StridedViewMut` for the destination and a `StridedView` for `x`, and let the pinned `strided_basic::zip_update2_into` (re-exported through `strided_kernel`) own the traversal with `|y, x| alpha*x + beta*y`. No compactness guard is needed there because both operands are stride-addressed. This path stages nothing tensor-sized: `strided_basic::zip_update2_into` re-validates destination injectivity and allocates bounded traversal metadata, so it is not byte-for-byte allocation-free, but the instrumented compact-staging path no longer runs (`MATERIALIZATIONS == 0` is the evidence). Compact `x` and strided `x` are both accepted directly; the prior one-time materialization of a strided `x` happens only on the dense compact-destination path.

Both loops execute inside the repository CPU context. One-thread sessions use a serial zip loop; multi-thread sessions use Rayon only inside `CpuExecutionContext::with_native_parallelism`, with disjoint destination chunks. Neither path allocates a full-size temporary.

### Overwriting scale

The compact path wraps `x` and the destination bytes as one-dimensional `StridedView`/`StridedViewMut` values and calls `strided_kernel::copy_scale_into`. The general path builds the same views from the caller's strides and offsets, including a destination view at a nonzero offset, and uses the same `copy_scale_into` traversal. `copy_scale_into` is the overwriting map (`dest[i] = alpha * src[i]`); it reads only `x`, so the destination's previous bytes never enter the computation. Both paths run under the caller-held execution token and stage nothing tensor-sized.

## Tests and benchmark

- CPU F32/F64/C32/C64 compact values for all operations against scalar references; complex VDOT conjugates only lhs.
- Strided lhs/rhs VDOT and norm consume provider/strided views; strided x AXPBY into a compact destination records exactly one materialization; the strided-destination path records none.
- Strided/offset destination regions inside a larger allocation (with compact and with strided `x`) accumulate the expected values and leave the surrounding bytes byte-identical.
- Invalid dtype/shape/placement/scalar/overlap cases prove destination bytes unchanged.
- `scale_read_into` overwrites NaN-filled F64 and C64 destinations with the exact expected values; compact and strided/offset destinations are covered, and bytes outside a destination region stay unchanged.
- Invalid scale dtype/shape/scalar/overlap cases prove destination bytes unchanged, while AXPBY with `beta = 0` still propagates an old destination NaN.
- Overflow/underflow and special-value regression cases for `norm_read` across `F32`/`F64`/`C32`/`C64` (`1e200`, `1e-200`, `1e30_f32`, `1e-30_f32`, subnormals, mixed buckets, `NaN`, `Inf`, empty, rank-0, strided views, and multi-thread reductions).
- A fake unsupported session returns typed `Unsupported` and records no transfer/fallback.
- Allocation instrumentation proves norm and fused AXPBY allocate no full-size temporary; VDOT allocates only rank-0 output plus provider-bounded bookkeeping.
- A downstream-style CG microfixture uses `copy_read_into`, VDOT, norm-squared, and AXPBY without manual element loops.
- A Criterion benchmark compares fused AXPBY with the prior composed/manual reference at representative lengths and one/multiple threads. Run it in release mode and record medians, allocation behavior, and the provider/reduction numerical-order note in the worklog.

## Numerical order

VDOT follows the selected dot provider's reduction order. Norm-squared and scaled Euclidean norm follow strided-kernel reduction order. Results are tested with dtype-appropriate tolerances rather than bitwise equality. AXPBY and scale are elementwise and deterministic for a fixed scalar implementation.

## Non-goals

- No CG/BiCGStab/multi-shift solver, stencil, shift, or convergence policy.
- No additional BLAS-1 catalog.
- No implicit transfer, host scalar extraction, or CPU fallback.
- No n-ary linear combination.
- No GPU implementation claim; unsupported sessions remain explicit until a backend overrides the methods.

## Verification

Run tensor contract tests/doctests, CPU `blas1` tests, allocation/alias/placement tests, the downstream microfixture, release benchmark, clippy, modified-file coverage review, and combined PR gates.
