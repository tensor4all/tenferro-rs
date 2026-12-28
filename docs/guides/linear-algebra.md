# Linear Algebra

tenferro exposes linear algebra through the `tenferro-linalg` operation crate.
Every operation has the same name and options on three layers: `LinalgOps`
for direct execution without autodiff (`a.svd(exec)`,
`a.svd_with(&opts, exec)`; the receiver is any `Tensor`, `TensorRead`,
`TypedTensor<T>`, or `TypedTensorView<T>`), `EagerLinalgOps` on the
`EagerSession` borrowed inside `EagerRuntime::with_eager_session` for eager
`backward()` / functional transform workflows (`sess.svd(&x)`), and
`TracedLinalgOps` on `TracedTensor` when the operation should be part of a
graph, `grad`/`vjp`/`jvp`, or repeated compile/run workflow (`t.svd()`). The
generated [operation registry](../spec/generated/api-ops.md#linalg) lists every
operation with its options type, layout handling, errors, and omissions.

## Setup

When working from a local checkout, use paths that match your project layout.
For a scratch crate created directly inside the `tenferro-rs` checkout, include
an empty `[workspace]` table:

```toml
[workspace]
```

Then add the dependencies:

```toml
[dependencies]
tenferro-runtime = { path = "../crates/tenferro-runtime" }
tenferro-cpu = { path = "../crates/tenferro-cpu" }
tenferro-ad = { path = "../crates/tenferro-ad" }
tenferro-linalg = { path = "../crates/tenferro-linalg", features = ["autodiff"] }
```

For published crates, use the same crate set with version requirements:

```toml
[dependencies]
tenferro-runtime = "..."
tenferro-cpu = "..."
tenferro-ad = "..."
tenferro-linalg = { version = "...", features = ["autodiff"] }
```

Concrete graph/runtime users can omit `tenferro-ad` and the `autodiff` feature
when they do not need eager linalg helpers or linalg AD rules. For
inference-only code, call the operations on `Tensor`/`TypedTensor` inside a
backend session (`LinalgOps`, for example `triangular_solve`, `solve`,
`cholesky`); that route needs no `autodiff`. There
is no separate eager-without-AD feature: `EagerSession` lives in `tenferro-ad`,
which is all that `autodiff` adds, so such a feature would save no dependency.
The examples below are Rust fragments; copy them into `fn main() -> Result<(),
Box<dyn std::error::Error>>` for a standalone binary. Most of them use
`CpuEngine::serial()` because their matrices are tiny. Production code builds
one pooled engine, `CpuEngine::new(Pool::builder().threads(n).build()?)`, and
passes it to every call; see [CPU Execution and Thread Pools](cpu-execution.md).

## Layer Coverage

| Layer | Linear algebra style |
| --- | --- |
| Concrete `Tensor` / `TensorRead` / `TypedTensor<T>` / `TypedTensorView<T>` | `LinalgOps` methods; the caller's `&mut dyn Engine` is the last argument |
| `EagerTensor` | `EagerLinalgOps` methods on a borrowed `EagerSession` behind `autodiff` (`sess.solve(&a, &b)`); tracked variables support `backward()` and functional transforms where AD rules support the operation |
| `TracedTensor` | `TracedLinalgOps` methods for graph execution and `grad`/`vjp`/`jvp` workflows |

CUDA is a backend/device choice for supported `Tensor`, `EagerTensor`, and
`TracedTensor` paths. It is not a separate linear algebra layer. See
[Devices and GPU](devices-and-gpu.md) for the CUDA support table.

## Operation Surface

Each operation below exists on all three layers (`LinalgOps`,
`EagerLinalgOps`, `TracedLinalgOps`) as `op` with default options and
`op_with(&XxxOptions)` with explicit options. An operation without options
(`solve`, `lstsq`, `householder_qr`, `lu`, `full_piv_lu`, `full_piv_lu_solve`,
`eig`, `eigvals`, `slogdet`, `det`, `inv`) has only `op` and has no Options
type or `_with` form. Multi-output operations return
named structs: `Svd { u, s, vh }`, `Qr { q, r }`, `Lu { p, l, u, parity }`,
`FullPivLu { p, l, u, q, parity }`, `Eig { values, vectors }`,
`Eigh { values, vectors }`, and `Slogdet { sign, log_abs_det }`.

| Operation family | Operations | Options |
| --- | --- | --- |
| Dense solve | `solve`; concrete `solve_into` (overwrite) | none |
| Least squares | `lstsq`; concrete `lstsq_into` (overwrite) | none |
| Triangular solve | `triangular_solve`, `triangular_solve_with` | `TriangularSolveOptions` (`side`, `uplo`, `op`, `diag`) |
| Cholesky | `cholesky`, `cholesky_with` | `CholeskyOptions` |
| SVD | `svd`, `svd_with`, `svdvals`, `svdvals_with` | `SvdOptions` (`shape(SvdShape::Full)` for full factors, `gauge`, `derivative_eps`, `driver`), `SvdvalsOptions` |
| QR | `qr`, `qr_with` | `QrOptions` |
| Incremental compact QR | `householder_qr`; state methods `HouseholderQr::from_factors`, `append_columns`, `r`, `q_columns` (eager: with `&mut EagerSession`; traced: on `TracedTensor` state); `apply_q_left` (concrete CPU state only: `Q * B` without materializing `Q`) | none |
| Rank-revealing QR | `rank_revealing_qr`, `rank_revealing_qr_with` | `RankRevealingQrOptions` |
| Hermitian eigen | `eigh`, `eigh_with`, `eigvalsh`, `eigvalsh_with` | `EighOptions`, `EigvalshOptions` |
| General eigen | `eig`, `eigvals` | none |
| LU | `lu` | none |
| Complete-pivot LU | `full_piv_lu`, `full_piv_lu_solve`; concrete `full_piv_lu_solve_into` (overwrite) | none |
| Rank-truncated complete-pivot LU | `full_piv_lu_truncated`, `full_piv_lu_truncated_with` (concrete layer only) | `FullPivLuTruncation` (`max_rank`, `abs_tol`, `rel_tol`) |
| Pseudoinverse | `pinv`, `pinv_with`; concrete `pinv_into` (overwrite) | `PinvOptions` (`rtol`) |
| Determinants | `det`, `slogdet` | none |
| Matrix inverse | `inv`; concrete `inv_into` (overwrite) | none |
| Norms | `norm`, `norm_with` | `NormOptions` (`ord: NormOrd`, `axes`, `keep_dims`) |

Options types are `#[non_exhaustive]`; build them with
`XxxOptions::default()` and the setters, for example
`PinvOptions::default().rtol(Some(1e-12))`. Axis arguments such as
`NormOptions::axes` are signed: `-1` is the last axis.

Eager decompositions take the `&mut EagerSession` from
`EagerRuntime::with_eager_session` as the receiver. Concrete methods take the
caller-held `&mut dyn Engine` as the last argument. Borrowed inputs
(`TensorRead`, `TypedTensorView<T>`, transposed or negative-stride views) use
the same method names as owned tensors. A provider may consume the borrowed
view without copying it when its own layout rules allow, and otherwise
materializes it once inside its own boundary; no zero-copy guarantee is made,
the borrowed source is never modified, and a provider that cannot read the view
returns a typed error instead of a narrowed result. The registry's `Layout`
entry states the rule per operation. A values-only backend capability
(`svdvals`, `eigvalsh`, `eigvals`) returns only the values tensor and does not
allocate singular/eigenvectors; unsupported providers return a typed error
rather than computing a full decomposition and discarding its factors.
`LinalgBackend` (`tenferro_linalg::provider::LinalgBackend`, not in the crate
root or the prelude) is the SPI provider contract used by backend
implementations and lower-level session tests, not by ordinary callers.

## Batch And Inner Parallelism

Batched decompositions have two independent kinds of parallel work:

- **Outer batch parallelism** runs independent matrices from the batch on the
  selected CPU domain or device execution context. The engine owns this
  scheduling and its resource budget.
- **Inner decomposition parallelism** partitions the factorization of one
  matrix. The selected provider owns this algorithmic decomposition, subject
  to the execution context passed by the engine.

For SVD, QR, Hermitian eigenvalue, and other batched linalg calls, the engine
must choose the outer fan-out and the provider must respect the selected inner
policy. A faer-backed CPU context can pass `Par::Seq` or `Par::Team` while
preserving one domain budget. The CPU backend owns no worker pool of its own, so
the engine's pool is the only thread count that applies and no inner thread set
can oversubscribe the outer batch; see [Choosing A Backend](choosing-a-backend.md)
for the policy. Providers must report unsupported decomposition or dtype
requests rather than silently changing the algorithm or execution backend.

## Concrete Solve

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_1 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_runtime::Tensor;

let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 0.0, 0.0, 9.0])?;
let b = Tensor::from_vec_col_major(vec![2, 1], vec![8.0_f64, 27.0])?;
let mut engine = CpuEngine::serial();
let x = a.solve(&b, &mut engine)?;

assert_eq!(x.shape(), &[2, 1]);
assert_eq!(x.as_slice::<f64>()?, &[2.0, 3.0]);
```
<!-- end-snippet-source -->

### Reusing CPU destinations across scaling, reduction and solve

Run from the repository root:

```sh
cargo run -p tenferro-linalg --example reusable_solve
```

The example uses one serial CPU engine and allocates the row-scaled matrix,
RHS column and solution buffers before the loop. `mul_into` broadcasts a
column of row weights into the preallocated matrix; `reduce_sum_keepdims_into`
reuses the RHS destination; and `solve_into` writes directly to the compact
column-major solution buffer. The reduction is a materialize-and-copy route:
internally it still computes into one same-device result temporary and copies
into the caller's RHS buffer. Provider LU scratch is separate from the
caller's buffers, and other destination layouts can require a full same-device
result followed by a copy. The example checks two different RHS inputs,
NaN-poisoned initial buffers, and the residual against the allocating RHS.

To reproduce the isolated warm solve allocation check (not a measurement of
all three stages), run:

```sh
cargo test -p tenferro-linalg --test cpu_linalg_allocation solve_into_and_complex_eigh_into_allocate_nothing_per_call
```

For the test's warmed 16 × 16 `f64` solve, the Rust allocator observes zero
allocation calls and thus zero newly allocated temporary bytes per measured
call. This does not count retained provider scratch or the reduction's
materialize-and-copy temporary.

## Conjugated Products

`A^H B` and `A B^H` are one `dot_general_with` call each: contract the rows (or
the columns) of both operands and set `DotGeneralOptions::lhs(Conj::Yes)` (or
`rhs`). The CPU engine passes the conjugation to its contraction kernel as a
flag, so no adjoint is built. Do not form `A^H` with a loop or with
`conj` + `transpose` before `matmul`. The eager session takes the same
options through `s.dot_general_with(&a, &b, config, &options)`:

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_conjugated -->
```rust
use num_complex::Complex64 as C;
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{CoreOps, DotGeneralConfig, TypedTensor};
use tenferro_tensor::{Conj, DotGeneralOptions};

let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let a = TypedTensor::<C>::from_vec_col_major(
    vec![2, 2],
    vec![C::new(1.0, 1.0), C::new(0.0, 2.0), C::new(3.0, 0.0), C::new(1.0, -1.0)],
)?;
let b = TypedTensor::<C>::from_vec_col_major(
    vec![2, 2],
    vec![C::new(1.0, 0.0), C::new(2.0, 0.0), C::new(0.0, 1.0), C::new(0.0, 0.0)],
)?;
let contract = |lhs: usize, rhs: usize| DotGeneralConfig {
    lhs_contracting_dims: [lhs].as_slice().into(),
    rhs_contracting_dims: [rhs].as_slice().into(),
    lhs_batch_dims: [].as_slice().into(),
    rhs_batch_dims: [].as_slice().into(),
};

// A^H B: contract the rows of both operands, conjugate the left one.
let ah_b = a.dot_general_with(
    &b,
    contract(0, 0),
    &DotGeneralOptions::default().lhs(Conj::Yes),
    &mut engine,
)?;
// A B^H: contract the columns of both operands, conjugate the right one.
let a_bh = a.dot_general_with(
    &b,
    contract(1, 1),
    &DotGeneralOptions::default().rhs(Conj::Yes),
    &mut engine,
)?;

// The same products through an explicitly built adjoint, for comparison only:
// this is the copy the options above avoid.
let a_h = a.conj(&mut engine)?.transpose(&[1, 0], &mut engine)?;
let b_h = b.conj(&mut engine)?.transpose(&[1, 0], &mut engine)?;
assert_eq!(ah_b.host_data()?, a_h.matmul(&b, &mut engine)?.host_data()?);
assert_eq!(a_bh.host_data()?, a.matmul(&b_h, &mut engine)?.host_data()?);

// Eager tier: the session method takes the same options. Untracked operands
// use the conjugating kernel; tracked operands record an explicit `conj` for
// reverse-mode AD.
let runtime = tenferro_ad::EagerRuntime::new()?;
let (a, b) = (tenferro_ad::Tensor::from_typed(a), tenferro_ad::Tensor::from_typed(b));
let eager_ah_b = runtime.with_eager_session(&mut engine, |s| {
    let a = s.constant_from(a)?;
    let b = s.constant_from(b)?;
    s.dot_general_with(&a, &b, contract(0, 0), &DotGeneralOptions::default().lhs(Conj::Yes))
})?;
assert_eq!(eager_ah_b.value()?.as_slice::<C>()?, ah_b.host_data()?);
```
<!-- end-snippet-source -->

Traced code has no `dot_general_with`; conjugate the operand with `conj()`
first. For three-operand products such as `D diag(c) D^H`, and for preparing
the conjugated operand once outside a loop, see
[Conjugated Operands](https://github.com/tensor4all/tenferro-sci-rs/blob/main/docs/guides/einsum.md#conjugated-operands). For a Hermitian rank-k
update that writes one triangle (HERK), see
[#2673](https://github.com/tensor4all/tenferro-rs/issues/2673).

### Blocked accumulation into a destination view

Run from the repository root:

```sh
cargo run -p tenferro-linalg --example blocked_accumulation
```

The example computes complex `C = A^H B` for `A` of shape `[K, M]` and `B` of
shape `[K, N]`, with `K = 10` tiled as `4 + 4 + 2` and `C` an offset/strided
view of a larger guard-filled parent buffer. The first tile uses
`Dest::overwrite` on the NaN-poisoned view, later tiles use
`Dest::accumulate`, and a separate call uses `Dest::scaled` on the same view.
A `K = 0` input has zero tiles; the example performs one overwrite contraction
on the empty axis so the destination becomes zero instead of keeping its
poison. The blocked and scaled results are checked against allocating
`dot_general_with` references within `64 * K * f64::EPSILON` relative max
error, and the guard elements outside the view stay unchanged.

To reproduce the warm allocation and temporary-byte measurements, run:

```sh
cargo test -p tenferro-cpu --test dot_into_allocations dot_into_requests_no_result_sized_temporary -- --nocapture
```

The test covers real and complex products (including complex conjugation),
batched and strided destinations, and serial and 2-thread engines. It asserts
zero allocator calls and zero newly allocated temporary bytes in steady state,
checks that no result-sized temporary appears, and prints the first, second,
warm and unretained-scratch byte counts for its odd 65 × 67, 193 × 195 and
385 × 387 shapes. On CPU, `matmul_into` and `dot_general_into` write compact
and strided host destinations directly for `f32`, `f64`, `c32` and `c64`.
CUDA writes compact destinations directly and stages a strided destination
through same-device compact scratch; providers using the trait default
materialize a result-sized temporary. Traced and eager layers have no
`dot_general_into`.

## Concrete Cholesky

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_2 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 1.0, 1.0, 3.0])?;
let mut engine = CpuEngine::serial();
let factor = a.cholesky(&mut engine)?;
let factor_t = factor.transpose(&[1, 0], &mut engine)?;
let reconstructed = factor.matmul(&factor_t, &mut engine)?;

assert_eq!(factor.shape(), &[2, 2]);
assert_eq!(a.shape(), &[2, 2]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
```
<!-- end-snippet-source -->

## Direct Decompositions

The same operation families are available outside traced graphs. Use concrete
or typed tensors for direct execution without autodiff, eager tensors when the result
should be produced immediately under an `EagerRuntime`, and traced helpers when
the operation belongs in a reusable graph. Use tracked eager tensors when the
result should remain connected to a scalar loss `backward()` pass or to
functional eager `grad`/`vjp`/`jvp` transforms.
For linalg eager helpers or linalg AD rules, add the `tenferro-ad` dependency
and enable `tenferro-linalg`'s `autodiff` feature.

When traced graph AD must linearize through linalg extension ops, include the
owned rule set in an explicit context:

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_3 -->
```rust
use tenferro_ad::AdContext;

let ad = AdContext::builder()
    .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules()?)?
    .build()?;
```
<!-- end-snippet-source -->

## Singular value decomposition

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_4 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Svd};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 2.0, 4.0])?;
let mut engine = CpuEngine::serial();
let Svd { u, s, vh: vt } = a.svd(&mut engine)?;

assert_eq!(u.shape(), &[2, 2]);
assert_eq!(vt.shape(), &[2, 2]);

let s_values = s.as_slice::<f64>()?;
let sigma = Tensor::from_vec_col_major(
    vec![2, 2],
    vec![s_values[0], 0.0, 0.0, s_values[1]],
)?;
let us = u.matmul(&sigma, &mut engine)?;
let reconstructed = us.matmul(&vt, &mut engine)?;

assert_eq!(a.shape(), &[2, 2]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
```
<!-- end-snippet-source -->

## Decomposition Options And SVD Truncation

SVD, QR, and Hermitian eigen decomposition expose options when you need an
opt-in deterministic sign or phase convention. The default remains the
backend's raw gauge. SVD and Hermitian eigen options also expose
`derivative_eps`, which regularizes AD formulas for repeated or nearly repeated
singular values or eigenvalues. It is not a backend solver tolerance and does
not change the forward decomposition algorithm.
In `f32` and `Complex32`, second derivatives of nearly repeated spectra lose
precision to rounding, and tuning `derivative_eps` does not restore it. Use `f64`
for real input and `Complex64` for complex input; see
[Second derivatives of `eigh` and `svd` in single precision](autodiff.md#second-derivatives-of-eigh-and-svd-in-single-precision).

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_5 -->
```rust
use tenferro_linalg::{Svd, SvdGauge, SvdOptions, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![3, 3],
    vec![
        3.0_f64, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 1.0,
    ],
)?;
let Svd { u, s, vh: vt } = a
    .svd_with(&SvdOptions::default()
            .gauge(SvdGauge::CanonicalPivot)
            .derivative_eps(1.0e-10))?;

let rank = 2;
let u_rank2 = u.slice_axis(1, 0..rank)?;
let s_rank2 = s.slice_axis(0, 0..rank)?;
let vt_rank2 = vt.slice_axis(0, 0..rank)?;

assert_eq!(u_rank2.concrete_shape()?, vec![3, 2]);
assert_eq!(s_rank2.concrete_shape()?, vec![2]);
assert_eq!(vt_rank2.concrete_shape()?, vec![2, 3]);
```
<!-- end-snippet-source -->

`SvdOptions::driver` selects an algorithm family. A provider may ignore it and
run its single SVD kernel, which is what the CPU providers do. `SvdDriver::Auto`
(the default) is the per-dtype accuracy-preserving choice on the CUDA backend:
Jacobi `gesvdj` for `f64` up to `512` and `f32` up to `64`, and QR-based
`gesvd` beyond those limits and for `c64`/`c32` at all sizes. `SvdDriver::Fast`
is the speed-first opt-in that extends `gesvdj` to `1536` (`f64`) and `2048`
(`f32`), accepting `gesvdj`'s higher reconstruction residual at large `n` while
still never selecting `Polar`. `SvdDriver::QrBased` or `SvdDriver::Jacobi`
forces one family regardless of size; which one is faster depends on the
singular-value spectrum, so measure on your workload. `SvdDriver::Polar` is
opt-in: it is the fastest family for `min(m, n) >= 256` (see the
`cuda_svd_driver` benchmark), but its small singular values are only accurate to
about `1e-6` of the largest, so do not combine it with an `eps`-scale truncation
(a pseudoinverse or tensor-network truncation at `1e-12`..`1e-14`) - the
retained rank can change. Its accuracy is also input-dependent: it was the most
accurate of the three families on ten-decade spectra and lost about two digits
against `QrBased` on a circulant-like matrix with the same spectrum. On the CUDA
backend, tenferro reads cuSOLVER's `h_err_sigma` perturbation bound and returns a
typed `BackendFailure` rather than silently wrong factors when the perturbation
is not small relative to the largest singular value (`h_err_sigma > 1e-6 * s_max`),
which rejects rank-deficient `F32`/`C32` requests and can also reject large
dense single-precision inputs (e.g. dense `f32` at `n = 2048` on A100 / CUDA
12.6). Explicit `Polar` also needs `cusolverDnXgesvdp`'s queried device
workspace, which grows with matrix size and dtype (e.g. dense `c64` at
`n = 2048` requests `348,522,624` bytes). That workspace comes from the
device pool and frees in stream order, so device free memory bounds its
size rather than any host-side byte budget, while the scope keepalive
remains subject to the runtime's pending-record cap
(`max_pending_records`, 1024 by default); a request that exceeds either
bound returns a typed `RuntimeState` error.

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_svd_driver -->
```rust
use tenferro_linalg::{Svd, SvdDriver, SvdOptions, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![3, 2],
    vec![
        3.0_f64, 1.0, 0.5,
        -2.0, 0.25, 1.5,
    ],
)?;
// Forces cuSOLVER `gesvd` on CUDA; CPU providers ignore the driver.
let Svd { u, s, vh: vt } = a.svd_with(&SvdOptions::default().driver(SvdDriver::QrBased))?;

assert_eq!(u.concrete_shape()?, vec![3, 2]);
assert_eq!(s.concrete_shape()?, vec![2]);
assert_eq!(vt.concrete_shape()?, vec![2, 2]);
```
<!-- end-snippet-source -->

`EighOptions::driver` is the same knob for the Hermitian eigensolver, but you
will rarely need it. `EighDriver::Auto` (the default) picks the fastest
divide-and-conquer family available; on the CUDA backend a single matrix goes to
`syevd`/`heevd` and a batch goes to `cusolverDnXsyevBatched`, which diagonalises
the whole batch in one launch at the same accuracy.
`EighDriver::DivideAndConquer` is the explicit spelling of that same choice. On an A100 that is 1024 batched 8x8
`f64` matrices in 0.37 ms against 105 ms for the per-matrix loop this default
used before, and 0.69 ms against 70 ms for 256 batched 32x32.

`EighDriver::Jacobi` selects the Jacobi eigensolver instead, batched the same
way. It is worth asking for only on batches of small matrices: on that A100 it
is slightly ahead at order 8 and 32 (0.27 ms and 0.38 ms) and behind from
there, by about 4x at order 128, and much further on wide spectra where it is
also the less accurate of the two. Measure your own shapes. CPU providers
ignore the driver.

`EighOptions::batch_policy` decides whether a real batch may fall back to one
launch per matrix. The default, `EighBatchPolicy::AllowPerMatrixFallback`, is the
routing above: a batched cuSOLVER routine when the loaded library provides one
and a per-matrix loop when it does not. If you promised your caller one launch
per batch, set `EighBatchPolicy::RequireBatched` instead and the loop becomes a
typed `Unsupported` error that names `cusolverDnXsyevBatched`, the missing fact
(cuSOLVER older than 11.7.1, or either batched symbol unresolved) and the loop it
declined. A single matrix is one call either way, so `RequireBatched` never
refuses one matrix or a batch of one.

The policy binds the two-output `eigh`. A traced graph that keeps only the
eigenvalues is pruned to the values-only operation, which carries the driver but
not the batch policy, so its recompute may take the per-matrix loop; keep both
outputs alive (or check the result) when the launch count has to survive tracing.

To branch before the call, use `tenferro_linalg::cuda_batched_eigh_available()`
on a `cuda` build: it reports the capability of the loaded cuSOLVER, and a
cuSOLVER that cannot be loaded is its typed load error rather than `false`. CPU
providers have no batched eigensolver at all, so they refuse `RequireBatched` for
a real batch; that is the same error, with the same advice.

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_eigh_driver -->
```rust
use tenferro_linalg::{Eigh, EighDriver, EighOptions, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

// A batch of two 2x2 symmetric matrices, batch on the trailing axis.
let a = trace.from_vec_col_major(
    vec![2, 2, 2],
    vec![
        2.0_f64, 0.5, 0.5, 3.0,
        4.0, -0.25, -0.25, 1.0,
    ],
)?;
// On CUDA this reaches `syevjBatched`: one launch for the whole batch.
// CPU providers ignore the driver.
let Eigh { values, vectors } =
    a.eigh_with(&EighOptions::default().driver(EighDriver::Jacobi))?;

assert_eq!(values.concrete_shape()?, vec![2, 2]);
assert_eq!(vectors.concrete_shape()?, vec![2, 2, 2]);
```
<!-- end-snippet-source -->

Use `slice_axis` for rank-preserving contiguous ranges and `take_axis` when the
selected axis needs repeated or reordered indices:

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_6 -->
```rust
use tenferro_linalg::{Svd, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![3, 3],
    vec![
        3.0_f64, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 1.0,
    ],
)?;
let Svd { u: _u, s, vh: _vt } = a.svd()?;
let repeated = s.take_axis(0, &[0, 1, 0])?;

assert_eq!(repeated.concrete_shape()?, vec![3]);
```
<!-- end-snippet-source -->

## QR decomposition

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_7 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Qr, QrGauge, QrOptions};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(
    vec![4, 3],
    vec![
        1.0_f64, 4.0, 7.0, 2.0,
        2.0, 5.0, 8.0, 3.0,
        3.0, 6.0, 10.0, 5.0,
    ],
)?;
let mut engine = CpuEngine::serial();
let Qr { q, r } = a.qr_with(&QrOptions::default().gauge(QrGauge::PositiveDiagonal), &mut engine)?;

let identity = Tensor::from_vec_col_major(
    vec![3, 3],
    vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
)?;
let reconstructed = q.matmul(&r, &mut engine)?;
let qt = q.transpose(&[1, 0], &mut engine)?;
let qtq = qt.matmul(&q, &mut engine)?;

assert_eq!(q.shape(), &[4, 3]);
assert_eq!(r.shape(), &[3, 3]);
assert_eq!(identity.shape(), &[3, 3]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
assert!(max_abs_diff(&qtq, &identity)? < 1.0e-12);
```
<!-- end-snippet-source -->

## Incremental compact Householder QR

Use compact Householder state when columns arrive in blocks and retaining an
explicit Q would be wasteful. The state owns private packed reflectors and
coefficients on the input device. `append_columns` factors only the new trailing
residual; it never refactorizes old columns. Materialize R or only the Q columns
you need:

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#incremental_householder_qr -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{QrGauge, QrOptions, LinalgOps};
use tenferro_runtime::{Tensor, CoreOps};

let initial = Tensor::from_vec_col_major(
    vec![3, 2],
    vec![1.0_f64, 2.0, 0.5, -1.0, 0.2, 2.0],
)?;
let block = Tensor::from_vec_col_major(vec![3, 1], vec![0.5_f64, 1.0, -2.0])?;
let accumulated = Tensor::from_vec_col_major(
    vec![3, 3],
    vec![1.0_f64, 2.0, 0.5, -1.0, 0.2, 2.0, 0.5, 1.0, -2.0],
)?;
let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
let mut engine = CpuEngine::serial();
let state = initial
    .householder_qr(&mut engine)?
    .append_columns(&block, &mut engine)?;
let q = state.q_columns(0..3, options, &mut engine)?;
let r = state.r(options, &mut engine)?;
let reconstructed = q.matmul(&r, &mut engine)?;

assert_eq!(q.shape(), &[3, 3]);
assert_eq!(r.shape(), &[3, 3]);
let error = reconstructed
    .as_slice::<f64>()?
    .iter()
    .zip(accumulated.as_slice::<f64>()?)
    .map(|(actual, expected)| (actual - expected).abs())
    .fold(0.0_f64, f64::max);
assert!(error < 1.0e-12);
```
<!-- end-snippet-source -->

The API is rank-2 and supports F32, F64, C32, and C64. Inputs in one state must
share dtype, placement, and row count. `from_factors` requires an exactly upper-
trapezoidal R. Rank-deficient primal states are supported, while AD is defined
on the full-rank differentiable domain. JVP/VJP propagate to the initial matrix,
factors, and every appended block through the accumulated-matrix tangent.

CUDA follows the normal explicit transfer rule: upload all inputs before state
construction and download only outputs you need. Compact state, append,
selected-Q extraction, R extraction, and positive-diagonal gauge remain on the
device; no CPU fallback is used. CUDA requires the same vendor-library setup as
other linalg operations. See [Devices and GPU](devices-and-gpu.md).

The frozen benchmark scope and acceptance thresholds are documented in the
[Phase-5 performance gate](../design/incremental-householder-qr-performance-gate.md).
They describe SRC-derived F64 matrices and do not imply equal speedups for every
shape, dtype, provider, or thread count.

## Hermitian eigenvalue decomposition

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_8 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{Eigh, LinalgOps};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 1.0, 2.0])?;
let mut engine = CpuEngine::serial();
let Eigh { values, vectors } = a.eigh(&mut engine)?;

assert_eq!(values.shape(), &[2]);
assert_eq!(vectors.shape(), &[2, 2]);

let value_slice = values.as_slice::<f64>()?;
let diagonal = Tensor::from_vec_col_major(
    vec![2, 2],
    vec![value_slice[0], 0.0, 0.0, value_slice[1]],
)?;
let vd = vectors.matmul(&diagonal, &mut engine)?;
let vt = vectors.transpose(&[1, 0], &mut engine)?;
let reconstructed = vd.matmul(&vt, &mut engine)?;

assert_eq!(a.shape(), &[2, 2]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
```
<!-- end-snippet-source -->

## Traced Cholesky Factorization

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_9 -->
```rust
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
use tenferro_linalg::TracedLinalgOps;
let trace = TraceContext::new();

let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 0.0, 0.0, 9.0])?;
let factor = a.cholesky()?;

let mut compiler = GraphCompiler::new();
let program = compiler.compile(&[&factor], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder
    .register_engine(runtime_engine_registration(&engine)?)?;
builder
    .install_extension_module(
        tenferro_linalg::extension_module::<CpuEngine>(runtime_engine_id()?)?,
    )?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;

assert_eq!(result.shape(), &[2, 2]);
assert_eq!(result.as_slice::<f64>()?, &[2.0, 0.0, 0.0, 3.0]);
```
<!-- end-snippet-source -->

## Traced Solve In A Graph

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_10 -->
```rust
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
use tenferro_linalg::TracedLinalgOps;
let trace = TraceContext::new();

let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 0.0, 0.0, 9.0])?;
let b = trace.from_vec_col_major(vec![2, 1], vec![8.0_f64, 27.0])?;
let x = a.solve(&b)?;

let mut compiler = GraphCompiler::new();
let program = compiler.compile(&[&x], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder
    .register_engine(runtime_engine_registration(&engine)?)?;
builder
    .install_extension_module(
        tenferro_linalg::extension_module::<CpuEngine>(runtime_engine_id()?)?,
    )?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;

assert_eq!(result.shape(), &[2, 1]);
assert_eq!(result.as_slice::<f64>()?, &[2.0, 3.0]);
```
<!-- end-snippet-source -->

## Complete-Pivot LU Solve

`full_piv_lu` returns `FullPivLu { p, l, u, q, parity }` with the reconstruction convention
`A = P^T * L * U * Q`, equivalently `P * A * Q^T = L * U`. The input may be square or
rectangular: for an `m x n` matrix with `k = min(m, n)`, `P` is `m x m`, `L` is unit lower
triangular `m x k`, `U` is upper triangular `k x n` and `Q` is `n x n`. In floating point the
numerical rank is the count of `|U_ii|` above a tolerance you choose (for example
`ε · max|U_ii|`); exact zeros are not to be expected. The derivative covers both shapes: `L` and `U` get tangents,
while `P`, `Q` and `parity` are locally constant. It is defined only where the pivots stay
unchanged and the leading `k x k` block of `U` is nonsingular, so it does not exist at a
rank-deficient input or where two pivot candidates tie. The `parity` output
is a real scalar tensor containing `+1` or `-1` for every input dtype (`F32` for `F32`/`C32` inputs
and `F64` for `F64`/`C64` inputs), on both the owned and the borrowed route. `full_piv_lu_solve` stays square-only and solves `A * x = b`; the lower-level backend contract also
exposes an explicit transpose flag.

`full_piv_lu_truncated` is the same complete-pivoting factorization (the same tlinalg/faer kernel) that stops early:
at `max_rank` pivots, or at the first pivot with `|pivot| <= max(abs_tol, rel_tol * |first pivot|)`. It returns
`FullPivLuTruncated { p, l, u, q, parity, rank }`: with the capacity `c = min(m, n, max_rank)`, `L` is `m x c` and `U`
is `c x n`, their columns and rows past an item's `rank` are zero, and `P`/`Q` stay full, so `P^T L U Q` is the
rank-`rank` approximation. `rank` is an `i64` tensor of the batch shape; batch items may stop at different ranks.
With default options the factors are bitwise those of `full_piv_lu` and `rank = min(m, n)`. It is a robustness route,
not a fast one: complete pivoting searches the whole trailing block at every step (measured 2-5x the time of
the partial-pivot `lu` at `n = 64..1024`, single thread; see `docs/worklogs/2026-12-01-full-piv-lu-truncated.md`).
It has no traced or eager form and no derivative, and CUDA returns `Unsupported`. `lu` and `full_piv_lu` are unchanged.

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#linear_algebra_11 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{FullPivLu, LinalgOps};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(
    vec![4, 4],
    vec![
        0.0_f64, 4.0, 7.0, 1.0,
        2.0, 5.0, 8.0, 0.0,
        3.0, 6.0, 10.0, 2.0,
        1.0, 2.0, 3.0, 4.0,
    ],
)?;
let b = Tensor::from_vec_col_major(vec![4, 1], vec![1.0_f64, 2.0, 3.0, 4.0])?;

let FullPivLu { p, l, u, q, parity } = a.full_piv_lu(&mut engine)?;
let pt = p.transpose(&[1, 0], &mut engine)?;
let pt_l = pt.matmul(&l, &mut engine)?;
let pt_lu = pt_l.matmul(&u, &mut engine)?;
let reconstructed = pt_lu.matmul(&q, &mut engine)?;
let x = a.full_piv_lu_solve(&b, &mut engine)?;

assert_eq!(p.shape(), &[4, 4]);
assert_eq!(a.shape(), &[4, 4]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
assert_eq!(parity.shape(), &[] as &[usize]);
let parity_value = parity
    .as_slice::<f64>()?
    .first()
    .copied()
    .ok_or_else(|| tenferro_tensor::Error::Internal("missing LU parity value".to_owned()))?;
assert!(parity_value == 1.0 || parity_value == -1.0);
assert_eq!(x.shape(), &[4, 1]);
```
<!-- end-snippet-source -->
