# Public operation registry (generated)

This page is generated from the operation registries (`api_ops!` in
`crates/<family>/src/api/registry.rs`; core in `tenferro-runtime`). Do not
edit it by hand: each family's section is rewritten by
`UPDATE_API_DOCS=1 cargo test -p <family> api_docs_are_current`, and the same
test fails when the committed section differs from the registry.

## Call grammar

```text
recv.op(operands…, exec)
recv.op_with(operands…, &opts, exec)
recv.op_into(operands…, &opts, exec, dest)

session.op(&x, operands…)          // eager: the session is the receiver
traced.op_with(operands…, &opts)   // traced: no exec, run through prepare → run
```

## Suffixes

| Suffix | Meaning |
|---|---|
| (none) | Default options; returns a new result. |
| `_with` | Explicit `XxxOptions`. |
| `_into` | Writes into a caller-provided `Dest` (`Overwrite`, `Accumulate` or `Scaled`), only where the registry declares it. |
| `_in_place` | Destructive update in place: consuming eager FFT (exception E01) or a borrowed CPU or CUDA buffer through `FftExecutor` (exception E23, in-place C2C FFT). |
| `_optional` | Eager AD only: `None` for an inactive input instead of an error; exception E11. |

`backward_with(&output, &seed)` (exception E11) takes its seed as an operand; it is
not the `_with` options form. Every other spelling of input kind, parameters, layer or output mode is not a
suffix: it is a receiver type, an options field or a `Dest` value.

<!-- api-ops:linalg:begin -->
## linalg

| Op | concrete | traced | eager | Suffixes |
|---|---|---|---|---|
| `svd` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `svd`, `svd_with`, `svd_into` (overwrite) |
| `svdvals` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `svdvals`, `svdvals_with`, `svdvals_into` (overwrite) |
| `qr` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `qr`, `qr_with`, `qr_into` (overwrite) |
| `householder_qr` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `householder_qr` |
| `rank_revealing_qr` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `rank_revealing_qr`, `rank_revealing_qr_with` |
| `lu` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `lu` |
| `full_piv_lu` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `full_piv_lu` |
| `full_piv_lu_truncated` | LinalgOps | — | — | `full_piv_lu_truncated`, `full_piv_lu_truncated_with` |
| `full_piv_lu_solve` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `full_piv_lu_solve` |
| `solve` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `solve`, `solve_into` (overwrite) |
| `lstsq` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `lstsq` |
| `triangular_solve` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `triangular_solve`, `triangular_solve_with`, `triangular_solve_into` (overwrite) |
| `cholesky` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `cholesky`, `cholesky_with`, `cholesky_into` (overwrite) |
| `eig` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eig` |
| `eigvals` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eigvals` |
| `eigh` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eigh`, `eigh_with`, `eigh_into` (overwrite) |
| `eigvalsh` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eigvalsh`, `eigvalsh_with`, `eigvalsh_into` (overwrite) |
| `slogdet` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `slogdet` |
| `det` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `det` |
| `inv` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `inv` |
| `pinv` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `pinv`, `pinv_with` |
| `norm` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `norm`, `norm_with` |

### svd

Singular value decomposition `a = u diag(s) vh`; `SvdShape::Full` returns the full-matrices factors. `svd_into` overwrites one destination per output.

- Options: `SvdOptions`
- Output: `Svd<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `u` and `vh` have the dtype of `a`; `s` is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `svd_into` writes straight into the destinations when all are compact column-major tensors of the output shapes and the options are the defaults (thin); otherwise it computes the decomposition and copies it in. The contents of the destinations are unspecified when the call fails.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - `SvdShape::Full` combined with a non-default `gauge`, `derivative_eps` or `driver` returns `Unsupported`: the full-matrices route has no gauge or derivative regularization yet
  - `SvdShape::Full` has no derivative: differentiating through it is unsupported
  - lanes (`CpuEngine::with_lanes`): `SvdShape::Thin`, `SvdShape::Full` and the gauge are available
  - `svd_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### svdvals

Singular values only, in descending order. `svdvals_into` overwrites a destination.

- Options: `SvdvalsOptions`
- Output: `R`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `svdvals_into` writes straight into `dest` when it is a compact column-major tensor of the shape of the result; otherwise it computes the singular values and copies them in. The contents of `dest` are unspecified when the call fails.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - `driver` is a hint for providers that can choose a driver; the current CPU provider ignores it
  - `svdvals_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### qr

Thin QR factorization `a = q r`. `qr_into` overwrites one destination per output.

- Options: `QrOptions`
- Output: `Qr<V>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `q` and `r` have the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `qr_into` writes straight into the destinations when both are compact column-major tensors of the output shapes and the options are the defaults; otherwise it computes the factorization and copies it in. The contents of the destinations are unspecified when the call fails.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): only the default `QrOptions` run in a lane; a non-default gauge returns `Unsupported`
  - `qr_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### householder_qr

Compact Householder QR: an opaque factorization state from which `r`, `q_columns` and `apply_q_left` are extracted.

- Options: none
- Output: `HouseholderQr<V>`
- Signature (concrete): `pub fn tenferro_linalg::HouseholderQr<tenferro_tensor::types::Tensor>::apply_q_left(&self, &tenferro_tensor::types::Tensor, tenferro_linalg::QrOptions, &mut dyn tenferro_tensor::backend::Engine) -> tenferro_tensor::error::Result<tenferro_tensor::types::Tensor>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64.
- Layout: The compact factorization takes a compact operand: an owned tensor is read in place, any other operand (a view or a typed tensor) is first made compact by the backend (same placement and dtype). Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `apply_q_left` (concrete `HouseholderQr<Tensor>` only): no eager or traced form and no automatic differentiation rule; the CPU provider implements it and every other provider returns `Unsupported`

### rank_revealing_qr

Column-pivoted QR with a numerical rank: `q`, `r`, `column_permutation` and `rank`.

- Options: `RankRevealingQrOptions`
- Output: `RankRevealingQrResult<V, I>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `q` and `r` have the dtype of `a`; `column_permutation` and `rank` are i64.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### lu

Partial-pivot LU `a = p l u`; `p` is a permutation matrix and `parity` is the real sign of the permutation.

- Options: none
- Output: `Lu<V>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `parity` (+1 or -1) have the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### full_piv_lu

Complete-pivot LU `p a qᵀ = l u` (`a = pᵀ l u q`) of an `m x n` matrix, square or rectangular: with `k = min(m, n)`, `p` is the `m x m` and `q` the `n x n` permutation matrix, `l` the unit-lower `m x k` and `u` the upper `k x n` factor, and `parity` the real sign of the permutations.

- Options: none
- Output: `FullPivLu<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `q` have the dtype of `a`; `parity` (+1 or -1) is real for every input dtype and both routes.
- Layout: A rank-2 matrix with non-negative strides is read in place; a negative stride or a batched input (rank >= 3) is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### full_piv_lu_truncated

Rank-truncated complete-pivot LU `p a qᵀ ≈ l u`: the factorization stops at `max_rank` pivots or at the first pivot that fails the absolute/relative tolerance, and reports the accepted `rank`. With default options it is `full_piv_lu` plus `rank = min(m, n)`.

- Options: `FullPivLuTruncation`
- Output: `FullPivLuTruncated<V, R, I>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `q` have the dtype of `a`; `parity` (+1 or -1) is real for every input; `rank` is i64. `l` is `m x c` and `u` is `c x n` with the capacity `c = min(m, n, max_rank)`; columns of `l` and rows of `u` past an item's rank are zero.
- Layout: A rank-2 matrix with non-negative strides is read in place; a negative stride or a batched input (rank >= 3) is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager layers: not available (no derivative is defined for a data-dependent rank)
  - CUDA: returns `Unsupported`, as `full_piv_lu` does
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### full_piv_lu_solve

Solves `a x = b` through the complete-pivot LU of `a`; a rank-deficient system is rejected.

- Options: none
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: `a` and `b` that are not owned compact tensors (views, typed tensors) are first made compact (same placement and dtype); owned tensors are read in place. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### solve

Solves `a x = b` with a partial-pivot LU of `a`; `solve_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: A rank-2 `a` with a rank-1 or rank-2 non-empty `b` is read in place (`b` is gathered straight into the right-hand side); any other shape or layout is gathered once into compact buffers of the same placement and dtype. `solve_into` writes the solution into `dest` directly when `dest` is a column-major matrix of the shape of `b`; otherwise it computes the solution and copies it in. Operands and `dest` must be on the same device; nothing is transferred.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - `solve_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### lstsq

Least-squares solution of `a x = b` for a tall or square, full-column-rank `a` (thin QR, then a triangular solve).

- Options: none
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: `a` is read like `qr` reads it (rank-2 with non-negative strides in place, otherwise gathered once into a compact buffer of the same placement and dtype); `b` is read in place by the contraction. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - an underdetermined (wide, `rows < cols`) system returns a `Validation` error
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### triangular_solve

Solves a triangular system with `a` (or its transpose) on the chosen side; only the selected triangle of `a` is read. `triangular_solve_into` overwrites a destination.

- Options: `TriangularSolveOptions`
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: A rank-2 `a` with non-negative strides is read in place and a rank-2 `b` is gathered straight into the right-hand side; any other shape or layout is gathered once into compact buffers of the same placement and dtype. Operands stay on their device; nothing is transferred. `triangular_solve_into` writes the solution straight into `dest` when `dest` is a compact column-major tensor of the shape of `b`; otherwise, and for the adjoint of a complex `a`, it computes the solution and copies it in. The contents of `dest` are unspecified when the call fails.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `triangular_solve_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### cholesky

Cholesky factor of a Hermitian positive-definite matrix: `l` (lower) or `u = l^H` (upper). `cholesky_into` overwrites a destination.

- Options: `CholeskyOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `l` has the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `cholesky_into` writes the lower factor straight into `dest` when `dest` is a compact column-major tensor of the shape of `a` (batched inputs included); otherwise, and for the upper factor, it computes the factor and copies it in. The contents of `dest` are unspecified when the call fails.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `cholesky_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### eig

General eigendecomposition `a v = v diag(values)`; eigenvectors have unit 2-norm.

- Options: none
- Output: `Eig<C>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `values` and `vectors` are complex (Complex32 for f32 and Complex32 input, Complex64 otherwise).
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`, `NumericalFailure(NonFinite)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### eigvals

Eigenvalues of a general matrix, as complex numbers.

- Options: none
- Output: `C`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is complex.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`, `NumericalFailure(NonFinite)`
- Omissions: none

### eigh

Eigendecomposition of a Hermitian matrix (the triangle named by `EighOptions::uplo` is read, lower by default); `values` are real and ascending. `eigh_into` overwrites one destination per output.

- Options: `EighOptions`
- Output: `Eigh<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `vectors` has the dtype of `a`; `values` is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigh_into` writes straight into the destinations when both are compact column-major tensors of the output shapes and the options are the defaults; otherwise it computes the decomposition and copies it in. The contents of the destinations are unspecified when the call fails.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - `driver` is a hint for providers that can choose a driver; the current CPU provider ignores it
  - lanes (`CpuEngine::with_lanes`): `EighOptions::uplo(Uplo::Upper)` returns `Unsupported`; the lane provider reads the lower triangle and a lane cannot conjugate and transpose the operand
  - `eigh_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### eigvalsh

Eigenvalues of a Hermitian matrix (the lower triangle is read), real and ascending. `eigvalsh_into` overwrites a destination.

- Options: `EigvalshOptions`
- Output: `R`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigvalsh_into` writes straight into `dest` when it is a compact column-major tensor of the shape of the result; otherwise it computes the eigenvalues and copies them in. The contents of `dest` are unspecified when the call fails.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - `driver` is a hint for providers that can choose a driver; the current CPU provider ignores it
  - `eigvalsh_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### slogdet

Sign and natural log of the absolute determinant of a square matrix.

- Options: none
- Output: `Slogdet<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `sign` has the dtype of `a`; `log_abs_det` is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### det

Determinant of a square matrix, computed as `sign * exp(log_abs_det)`.

- Options: none
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### inv

Inverse of a square matrix (a solve against the identity).

- Options: none
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.
- Layout: A rank-2 `a` is read in place by the solve (the identity right-hand side is allocated compact); any other shape or layout is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### pinv

Moore-Penrose pseudoinverse through the SVD; singular values below `rtol * max(s)` are dropped.

- Options: `PinvOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the SVD. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### norm

Vector or matrix norm over the chosen axes, selected by `NormOrd`; `NormOrd::Zero` counts entries `!= 0` (NaN counts as nonzero).

- Options: `NormOptions`
- Output: `R`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is real.
- Layout: `NormOrd::Frobenius` over all axes of a strided operand is one fused pass that reads it in place; the other orders read the operand through strided reductions, and a matrix norm over axes that are not the leading two first moves them to the front (a layout change of the same placement and dtype). Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E08 | retired | `tenferro_linalg::svd_with_exec`<br>`tenferro_linalg::svd_values_with_exec`<br>`tenferro_linalg::qr_with_exec`<br>`tenferro_linalg::eigh_with_exec`<br>`tenferro_linalg::eigh_values_with_exec`<br>`tenferro_linalg::eig_values_with_exec` | free functions that run a factorization on a borrowed execution bundle and buffer pool | legacy \| free function | `tenferro_linalg::with_exec` | retired: replaced by CpuEngine::with_lanes, which hands each lane an engine that runs the ordinary grammar (view.svd_with(&opts, lane)); the six entries were added for #2462 to split threads into lanes | retired: the P7 prototype verified lifetime, buffer reuse, nesting and concurrency, and no retention after the call; the lane route keeps the steady-state allocation counts of the former entries | met: the six functions, their module and the Borrowed-Exec section of the crate docs were removed (#2552 S3); lanes and the grammar replace them |

<!-- api-ops:linalg:end -->

<!-- api-ops:core:begin -->
## core

| Op | concrete | traced | eager | Suffixes |
|---|---|---|---|---|
| `exp` | CoreOps | described | described | `exp` |
| `neg` | CoreOps | described | described | `neg`, `neg_into` (overwrite) |
| `sign` | CoreOps | described | described | `sign` |
| `conj` | CoreOps | described | described | `conj`, `conj_into` (overwrite) |
| `log` | CoreOps | described | described | `log` |
| `expm1` | CoreOps | described | described | `expm1` |
| `log1p` | CoreOps | described | described | `log1p` |
| `erf` | CoreOps | described | described | `erf` |
| `erfc` | CoreOps | described | described | `erfc` |
| `sin` | CoreOps | described | described | `sin` |
| `cos` | CoreOps | described | described | `cos` |
| `tanh` | CoreOps | described | described | `tanh` |
| `sqrt` | CoreOps | described | described | `sqrt` |
| `rsqrt` | CoreOps | described | described | `rsqrt` |
| `abs` | CoreOps | described | described | `abs` |
| `sigmoid` | CoreOps | described | described | `sigmoid` |
| `silu` | CoreOps | described | described | `silu` |
| `softplus` | CoreOps | described | described | `softplus` |
| `gelu` | CoreOps | described | described | `gelu` |
| `gelu_tanh` | CoreOps | described | described | `gelu_tanh` |
| `mul` | CoreOps | described | described | `mul`, `mul_into` (overwrite) |
| `sub` | CoreOps | described | described | `sub`, `sub_into` (overwrite) |
| `div` | CoreOps | described | described | `div`, `div_into` (overwrite) |
| `rem` | CoreOps | described | described | `rem` |
| `pow` | CoreOps | described | described | `pow` |
| `xlogy` | CoreOps | described | described | `xlogy` |
| `maximum` | CoreOps | described | described | `maximum` |
| `minimum` | CoreOps | described | described | `minimum` |
| `add` | CoreOps | described | described | `add`, `add_into` (overwrite) |
| `matmul` | CoreOps | described | described | `matmul` |
| `compare` | CoreOps | described | described | `compare` |
| `clamp` | CoreOps | described | described | `clamp` |
| `where_select` | CoreOps | described | described | `where_select` |
| `dot_general` | CoreOps | described | described | `dot_general`, `dot_general_with` |
| `reduce_sum` | CoreOps | described | described | `reduce_sum` |
| `reduce_max` | CoreOps | described | described | `reduce_max` |
| `reduce_min` | CoreOps | described | described | `reduce_min` |
| `reduce_prod` | CoreOps | described | described | `reduce_prod` |
| `reduce_sum_squares` | CoreOps | described | described | `reduce_sum_squares` |
| `reduce_mean` | CoreOps | described | described | `reduce_mean` |
| `reshape` | CoreOps | described | described | `reshape` |
| `broadcast_in_dim` | CoreOps | described | described | `broadcast_in_dim` |
| `transpose` | CoreOps | described | described | `transpose` |
| `reverse` | CoreOps | described | described | `reverse` |
| `tril` | CoreOps | described | described | `tril` |
| `triu` | CoreOps | described | described | `triu` |
| `extract_diag` | CoreOps | described | described | `extract_diag` |
| `embed_diag` | CoreOps | described | described | `embed_diag` |
| `slice` | CoreOps | described | described | `slice` |
| `pad` | CoreOps | described | described | `pad` |
| `gather` | CoreOps | described | described | `gather` |
| `scatter` | CoreOps | described | described | `scatter` |
| `dynamic_slice` | CoreOps | described | described | `dynamic_slice` |
| `dynamic_update_slice` | CoreOps | — | — | `dynamic_update_slice` |
| `concatenate` | CoreOps | described | described | `concatenate` |
| `convert` | CoreOps | described | described | `convert` |
| `cast` | CoreOps | described | described | `cast` |
| `scale_real` | CoreOps | described | described | `scale_real` |
| `scale_complex` | CoreOps | described | described | `scale_complex` |
| `softmax` | CoreOps | described | described | `softmax` |
| `log_softmax` | CoreOps | described | described | `log_softmax` |
| `masked_softmax` | CoreOps | described | described | `masked_softmax` |
| `masked_log_softmax` | CoreOps | described | described | `masked_log_softmax` |
| `take_along_axis` | CoreOps | described | described | `take_along_axis` |
| `layer_norm` | CoreOps | described | described | `layer_norm` |
| `rms_norm` | CoreOps | described | described | `rms_norm` |
| `select` | — | described | described | `select` |
| `stack` | — | described | described | `stack` |
| `index_select` | — | described | described | `index_select` |
| `slice_axis` | — | described | described | `slice_axis` |
| `take_axis` | — | described | described | `take_axis` |
| `take_rows` | — | — | described | `take_rows` |
| `take_cols` | — | — | described | `take_cols` |
| `take_block` | — | — | described | `take_block` |
| `dynamic_truncate` | — | described | — | `dynamic_truncate` |
| `pad_to_match` | — | described | — | `pad_to_match` |

### exp

Elementwise exponential.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### neg

Elementwise negation.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `neg_into` writes the result into the destination's storage.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced: only `neg`; `neg_into` exists on the concrete and eager layers (eager: `EagerSession::neg_into` writes a caller-owned `Tensor` destination and rejects tracked operands)

### sign

Elementwise sign.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### conj

Elementwise complex conjugate (identity on real dtypes).

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `conj_into` writes the result into the destination's storage.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced: only `conj`; `conj_into` exists on the concrete and eager layers (eager: `EagerSession::conj_into` writes a caller-owned `Tensor` destination and rejects tracked operands)

### log

Elementwise natural logarithm.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### expm1

Elementwise `exp(x) - 1`.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### log1p

Elementwise `log(1 + x)`.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### erf

Elementwise error function.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### erfc

Elementwise complementary error function.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::erfc(&self) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: f32 or f64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### sin

Elementwise sine.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### cos

Elementwise cosine.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### tanh

Elementwise hyperbolic tangent.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### sqrt

Elementwise square root.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### rsqrt

Elementwise reciprocal square root.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### abs

Elementwise absolute value; complex inputs return their modulus.

- Options: none
- Output: `R`
- Dtypes: Any numeric dtype; complex inputs return the real dtype of the same precision.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### sigmoid

Logistic sigmoid.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### silu

SiLU (`x * sigmoid(x)`).

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### softplus

Softplus `log(1 + exp(x))`.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### gelu

GELU with the exact error function.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### gelu_tanh

GELU with the tanh approximation.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### mul

Elementwise product with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `mul_into` writes the result into the destination's storage.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced: only `mul`; `mul_into` exists on the concrete and eager layers (eager: `EagerSession::mul_into` writes a caller-owned `Tensor` destination and rejects tracked operands)

### sub

Elementwise difference with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sub_into` writes the result into the destination's storage.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced: only `sub`; `sub_into` exists on the concrete and eager layers (eager: `EagerSession::sub_into` writes a caller-owned `Tensor` destination and rejects tracked operands)

### div

Elementwise quotient with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `div_into` writes the result into the destination's storage. An integer division by zero is a numerical failure; `div_into` may report it after writing, which leaves the destination contents unspecified.
- Errors: `Validation`, `Unsupported`, `NumericalFailure`
- Omissions:
  - traced: only `div`; `div_into` exists on the concrete and eager layers (eager: `EagerSession::div_into` writes a caller-owned `Tensor` destination and rejects tracked operands)

### rem

Elementwise remainder with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### pow

Elementwise power with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### xlogy

Elementwise x * log(y) with xlogy(0, y) = 0 for non-NaN y, with broadcasting.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::xlogy(&self, &tenferro_runtime::traced::TracedTensor) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: Both operands share a real float dtype (f32 or f64); the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### maximum

Elementwise maximum with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### minimum

Elementwise minimum with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### add

Elementwise sum with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `add_into` writes the result into the destination's storage.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced: only `add`; `add_into` exists on the concrete and eager layers (eager: `EagerSession::add_into` writes a caller-owned `Tensor` destination and rejects tracked operands)

### matmul

Matrix product of the two leading axes, batched over trailing axes.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### compare

Elementwise comparison with broadcasting; returns a `bool` tensor.

- Options: none
- Output: `B`
- Dtypes: Both operands share a dtype; the result is `bool`.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### clamp

Elementwise clamp to `[lower, upper]` with broadcasting.

- Options: none
- Output: `V`
- Dtypes: All operands share a real dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### where_select

Elementwise selection: `on_true` where the receiver is true, `on_false` elsewhere, with broadcasting. The receiver is the `bool` condition; a typed receiver must be `TypedTensor<bool>`.

- Options: none
- Output: `<Y::Repr as tenferro_tensor::Repr>::Value`
- Dtypes: Receiver `bool`; the branches share a dtype, which is the result dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### dot_general

General contraction with batch dimensions (`DotGeneralConfig`); `DotGeneralOptions` conjugates an operand.

- Options: `tenferro_tensor::DotGeneralOptions`
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced: no `dot_general_with`; conjugate an operand with `conj()` first

### reduce_sum

Sum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_max

Maximum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_min

Minimum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_prod

Product over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_sum_squares

Sum of squared magnitudes over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_mean

Mean over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reshape

Reshape to `shape` in column-major element order.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. A view that is not compact in column-major order is gathered by the engine; reshape is a data operation, not a metadata query.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### broadcast_in_dim

Broadcast to `shape`; `dims[i]` is the output axis of input axis `i` (an IR-level dimension map, unsigned like the `*Config` structs).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### transpose

Permute axes; `perm` is signed (`-1` is the last axis).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reverse

Reverse the order of elements along `axes` (signed).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### tril

Lower triangle of the two leading axes relative to diagonal `k`.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### triu

Upper triangle of the two leading axes relative to diagonal `k`.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### extract_diag

Extract the diagonal of axes `axis_a` and `axis_b` (signed).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### embed_diag

Embed axis `axis_a` of the receiver as the diagonal of a new axis pair; `axis_b` (signed, against the output rank) is the position of the inserted axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### slice

Static strided slice (`SliceConfig`).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### pad

Pad with edge and interior padding (`PadConfig`).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### gather

XLA-style gather (`GatherConfig`); `indices` is an integer tensor of any representation.

- Options: none
- Output: `V`
- Dtypes: Operand: any dtype; indices: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### scatter

XLA-style scatter (`ScatterConfig`); `indices` and `updates` may have any representation.

- Options: none
- Output: `V`
- Dtypes: Operand and updates share a dtype; indices: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### dynamic_slice

Slice of `sizes` starting at the run-time `starts` (an integer vector).

- Options: none
- Output: `V`
- Dtypes: Operand: any dtype; starts: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### dynamic_update_slice

Copy of the receiver with `update` written at the run-time `starts`.

- Options: none
- Output: `V`
- Dtypes: Operand and update share a dtype; starts: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: not available

### concatenate

Concatenate `inputs` along `axis` (signed). Called as `CoreOps::concatenate(&[&a, &b], axis, exec)`.

- Options: none
- Output: `V`
- Dtypes: All inputs share a dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### convert

Checked dtype conversion along tenferro's promotion lattice. The result is a dtype-erased `Tensor` because its dtype is a run-time value.

- Options: none
- Output: `tenferro_tensor::Tensor`
- Dtypes: Any source dtype the conversion supports; the result has dtype `to`.
- Layout: Every receiver is read through `TensorRead` by the engine's `*_read` entry: an owned tensor, a typed tensor and a borrowed view reach the same body. CPU reads a supported strided or offset view in place and does not gather it first. A backend whose conversion kernel takes one flat span (CUDA's `Convert`) gathers a borrowed view once into compact storage of the same placement and dtype; a backend without such a conversion route reports an error rather than falling back to the host.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### cast

Explicit, possibly lossy dtype projection. The result is a dtype-erased `Tensor` because its dtype is a run-time value.

- Options: none
- Output: `tenferro_tensor::Tensor`
- Dtypes: Any source dtype the conversion supports; the result has dtype `to`.
- Layout: Every receiver is read through `TensorRead` by the engine's `*_read` entry: an owned tensor, a typed tensor and a borrowed view reach the same body. CPU reads a supported strided or offset view in place and does not gather it first. A backend whose conversion kernel takes one flat span (CUDA's `Convert`) gathers a borrowed view once into compact storage of the same placement and dtype; a backend without such a conversion route reports an error rather than falling back to the host.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### scale_real

Multiply by a real scalar.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### scale_complex

Multiply by a complex scalar.

- Options: none
- Output: `V`
- Dtypes: Complex32 or Complex64.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### softmax

Softmax along `axis` (signed).

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### log_softmax

Log-softmax along `axis` (signed).

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### masked_softmax

Softmax along `axis` over the entries where `mask` is true.

- Options: none
- Output: `V`
- Dtypes: Input f32 or f64; mask `bool` of any representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### masked_log_softmax

Log-softmax along `axis` over the entries where `mask` is true.

- Options: none
- Output: `V`
- Dtypes: Input f32 or f64; mask `bool` of any representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### take_along_axis

Gather along `axis` (signed) with per-position integer `indices`.

- Options: none
- Output: `V`
- Dtypes: Input: any dtype; indices: an integer dtype.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### layer_norm

Layer normalization over `axis` (signed) with optional affine `weight` and `bias`.

- Options: none
- Output: `V`
- Dtypes: f32 or f64; weight and bias share the input representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### rms_norm

RMS normalization over `axis` (signed) with optional affine `weight` and `bias`.

- Options: none
- Output: `V`
- Dtypes: f32 or f64; weight and bias share the input representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### select

Alias of `where_select` with the condition as the first argument.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: use `where_select`

### stack

Stack equally shaped tensors along a new signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `reshape` and `concatenate`

### index_select

Select positions along a signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `gather`

### slice_axis

Slice a range along a signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `slice`

### take_axis

Take the listed positions along a signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `gather`

### take_rows

Take the listed rows of a matrix.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and traced: not available

### take_cols

Take the listed columns of a matrix.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and traced: not available

### take_block

Take a block given row and column positions.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and traced: not available

### dynamic_truncate

Truncate a signed axis to a run-time size.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and eager: not available

### pad_to_match

Zero-pad a signed axis to the size of a reference tensor.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Recorded as graph operations (traced) or executed by the eager engine.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and eager: not available

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E03 | retained | `tenferro_einsum::ConcreteEinsumPlan::clear_cpu_cache`<br>`tenferro_einsum::ConcreteEinsumPlan::cpu_cache_stats` | plan-cache owner methods of the concrete einsum plan (clearing and inspecting the cache) | cache owner \| inherent method | `tenferro_einsum::concrete` | the plan owns its CPU numerical descriptor cache; a cache owner exposes its cache, and clearing or inspecting it is not a tensor operation and has no options, inputs or destination | the einsum registry tests, the cache tests and the doctests of both methods; the plan's execute/execute_into follow the grammar (inputs, exec, dest) | kept while ConcreteEinsumPlan owns a CPU cache |
| E04 | retained | `tenferro_runtime::TraceContext`<br>`tenferro_runtime::GraphCompiler::compile`<br>`tenferro_runtime::Runtime::prepare`<br>`tenferro_runtime::Runtime::run`<br>`tenferro_runtime::TraceContext::finish` | trace, compile, prepare and run lifecycle | lifecycle \| builder | `tenferro_runtime::{trace, graph, runtime}` | program construction and execution are not tensor operations; their shapes are fixed by the runtime lifecycle tests | the runtime lifecycle tests; no automated signature gate (the former snapshot diff was removed in #2663) | kept |
| E05 | retained | `tenferro_tensor::Tensor::shape`<br>`tenferro_tensor::Tensor::dtype`<br>`tenferro_tensor::TypedTensor::as_view`<br>`tenferro_tensor::TypedTensorView::transpose_view`<br>`tenferro_tensor::TypedTensorView::slice_view`<br>`tenferro_runtime::TracedTensor::rank`<br>`tenferro_runtime::TracedTensor::sym_size`<br>`tenferro_runtime::TracedTensor::axis_sym_dim`<br>`tenferro_runtime::TracedTensor::shape_of` | descriptor-only operations and metadata queries | metadata \| view | `tenferro_tensor, tenferro_runtime::traced` | they never touch element data, so they take no engine and are not operations of the grammar | tenferro-runtime `metadata_queries_and_views_do_not_copy` (pointer identity) | kept |
| E06 | retained | `tenferro_cpu::with_borrowed_cpu_engine`<br>`tenferro_tensor::Dest::into_accumulation`<br>`num_complex::Complex` | approved external types and owner-scoped doc-hidden bridges | bridge \| external type | `tenferro_cpu, tenferro_tensor::dest` | the lane bridge lets tenferro-linalg reach the lane engine (#2552 S2b); into_accumulation maps a Dest to the backend accumulation descriptor (#2552 Q3); num_complex is the public complex scalar | listed symbol by symbol in api/allowlist.txt; the bridges are #[doc(hidden)] | kept while the owners need the bridge |
| E09 | retained | `tenferro_einsum::Error`<br>`tenferro_einsum::PlanningError`<br>`tenferro_einsum::parse_einsum_subscripts`<br>`tenferro_einsum::parse_einsum_notation`<br>`tenferro_einsum::ContractionTree::optimize`<br>`tenferro_einsum::ContractionTree::optimize_with_options`<br>`tenferro_einsum::ContractionTree::from_pairs`<br>`tenferro_linalg::Error`<br>`tenferro_fft::EagerFftInPlaceError` | domain errors of parsers and planners (einsum parser and contraction planner), and failures that return ownership | error \| domain | `the owning family crates` | parsers and planners report einsum-domain errors; the grammar's operations wrap them (concrete: tenferro_tensor::Error::Extension, traced/eager: tenferro_runtime::Error::Extension) as the `source()` of the layer error | the error-cause tests of each family; the einsum error-cause tests reach tenferro_einsum::Error::InvalidSubscripts through source() on all three layers | kept |
| E10 | retained | `tenferro_tensor::Engine`<br>`tenferro_tensor::TensorDot`<br>`tenferro_tensor::TensorDot::dot_general_read_into_accum`<br>`tenferro_tensor::Engine::axpby_read_into_accum`<br>`tenferro_tensor::Engine::norm_read`<br>`tenferro_tensor::Engine::scale_read_into`<br>`tenferro_linalg::provider::LinalgBackend`<br>`tenferro_fft::provider::FftBackend` | backend and provider traits and their read/accumulate hooks | provider contract \| trait | `tenferro_tensor::backend, tenferro_linalg::provider, tenferro_fft::provider` | a provider-facing contract, not the user grammar (#3017 decision (a)): the family provider traits live in a `provider` module and leave the crate root and the prelude, and a new hook name must be `op` + `_read` [`_into` [`_accum`]]; existing hooks outside that grammar (`svd_full`, `*_with_options`, ...) are grandfathered and listed by `--report` | the backend contract tests of each crate; scripts/check-api-added-names.py (hook grammar on added names, no provider trait but `Engine` in a prelude) | kept |
| E16 | retained | `tenferro_ad::TracedTensorAdExt::checkpoint` | checkpointing a traced tensor (`TracedTensor::checkpoint`, declared by `TracedTensorAdExt`): compile, prepare and run the recorded prefix now and keep its value | lifecycle \| traced method | `tenferro_ad::traced` | a traced-layer method that runs the graph, so it takes the compiler, the runtime and the execution engine; it is a lifecycle step (E04), not a tensor operation of the grammar, and has no registry row (#3017 evidence row 1) | tenferro-ad `tests/integration/checkpoint.rs` | the checkpoint moves to the runtime lifecycle (prepare/run) or to an eager session method |
| E17 | retained | `tenferro_tensor::backend::index_select`<br>`tenferro_tensor::backend::stack` | provider-side free functions over an engine: `index_select(exec, ..)` and `stack(exec, ..)` | provider helper \| free function | `tenferro_tensor::backend` | helpers for backend and runtime implementors that take the engine first (the retired convention); the user spellings are `TracedTensor::index_select`/`stack` and the eager session methods (#3017 evidence row 2) | tenferro-tensor `src/tests/backend_default_read_tests.rs` | made crate-private or moved behind the provider module when no other crate calls them |
| E18 | retained | `tenferro_cpu::CpuEngine::copy_into` | typed strided copy on the CPU engine | engine method \| copy | `tenferro_cpu::engine` | an `_into` without `Dest`: an engine-level typed view copy used by CPU kernels, not a tensor operation of the grammar (#3017 evidence row 3) | tenferro-cpu `src/tests/cpu_tests/managed_copy_boundaries.rs` | renamed, or replaced by a `Dest` form, when the engine method surface is revised |
| E19 | retained | `tenferro_tensor::TensorElementwise`<br>`tenferro_tensor::TensorAnalytic`<br>`tenferro_tensor::TensorStructural`<br>`tenferro_tensor::TensorReduction`<br>`tenferro_tensor::TensorDot`<br>`tenferro_tensor::SessionCachedDot`<br>`tenferro_tensor::TensorIndexing`<br>`tenferro_tensor::TensorViewCanonicalization`<br>`tenferro_tensor::TensorFusion`<br>`tenferro_tensor::TensorBuffer`<br>`tenferro_tensor::TensorDeviceTransfer`<br>`tenferro_tensor::TensorBackendOps` | tracking row: the provider traits of tenferro-tensor are still re-exported at the crate root | provider contract \| tracking | `tenferro_tensor::backend` | decision (a) of #3017 moves provider traits out of the user paths; tenferro-tensor's `backend` module is its provider module, and its traits are named through the crate root by every backend and family crate, so that relocation is a separate change. `Engine` stays at the root and in the preludes: it is the `exec` type of the grammar. The hook grammar already applies to these traits | scripts/check-api-added-names.py treats `tenferro_tensor::backend` as a provider module | the root re-exports are removed and the consumers import from `tenferro_tensor::backend` |
| E24 | retained | `tenferro_gpu::cuda::raw::Session::module`<br>`tenferro_gpu::cuda::raw::ModuleHandle::artifact_key`<br>`tenferro_gpu::cuda::raw::ModuleHandle::function`<br>`tenferro_gpu::cuda::raw::ModuleHandle::launch` | foreign-source CUDA module compilation and launch inside the raw session (`Session::module` and `ModuleHandle`) | raw CUDA interop \| module lifecycle | `tenferro_gpu::cuda::raw` | Distinct from `module_id`: not `ExtensionModule::module_id` (runtime extension identifier): public foreign-source CUDA compilation entry point requested by #3036, #3035, and #2991 item 5 that compiles caller-owned CUDA source through the runtime's bounded persistent artifact cache (`TENFERRO_CUDA_ARTIFACT_CACHE`) with explicit `ModuleOptions::fmad`, caches loaded modules per `CudaRuntime`, and launches on the raw session stream; not a tensor operation of the three-layer grammar | tenferro-gpu `src/cuda/foreign_module/tests.rs` (host fake-compiler unit tests) and `tests/seam_raw.rs::foreign_module_persists_across_processes_via_artifact_cache` (CUDA device test) | kept |
| E25 | retained | `tenferro_gpu::cuda::raw::Session::alloc_bytes_uninit`<br>`tenferro_gpu::cuda::raw::Session::alloc_output_uninit`<br>`tenferro_gpu::cuda::raw::UninitOutput::raw_ptr`<br>`tenferro_gpu::cuda::raw::UninitOutput::with_ptr`<br>`tenferro_gpu::cuda::raw::UninitOutput::shape`<br>`tenferro_gpu::cuda::raw::UninitOutput::byte_len`<br>`tenferro_gpu::cuda::raw::UninitOutput::assume_init` | uninitialized raw CUDA session allocations (`Session::alloc_bytes_uninit`, `Session::alloc_output_uninit`, and `UninitOutput`) | raw CUDA interop \| allocation lifecycle | `tenferro_gpu::cuda::raw` | public uninitialized device allocation entries requested by #3065 next to `Session::alloc_bytes` and `Session::alloc_output`, backed by `t4a_cuda_runtime::RawScope::alloc_uninit` without enqueuing `cuMemsetD8Async`; `UninitOutput` exposes only the raw device pointer, shape, and byte length and converts to `TypedTensor` exclusively through `unsafe fn assume_init(self)` (`MaybeUninit`-style); not a tensor operation of the three-layer grammar | tenferro-gpu `src/cuda/raw/tests.rs` (host boundary validation), `UninitOutput` doctests (`compile_fail,E0521` and `compile_fail,E0308`), and `tests/seam_raw.rs` (`uninit_output_written_on_session_stream_reads_back_unchanged`, `uninit_allocations_submit_zero_memsets_and_free_when_dropped_unwritten`, `zeroed_alloc_bytes_and_alloc_output_zero_fill_and_increment_counter`) | kept |
| E26 | retained | `tenferro_cpu::with_cpu_engine`<br>`tenferro_cpu::CpuEngine::uninit_output` | pooled host outputs for extension kernels: recognizing the CPU engine behind a generic `Engine` (`with_cpu_engine`) and taking an uninitialized output from its buffer pool (`CpuEngine::uninit_output`) | extension interop \| allocation lifecycle | `tenferro_cpu::engine` | #2694 step 2: an extension kernel generic over its engine needs the CPU counterpart of `tenferro_gpu::cuda::raw::with_cuda_engine` and a pooled `UninitOutput` (the public replacement of `tenferro_cpu_basic::PooledUninitOutput`); engine downcast and buffer allocation are not tensor operations of the three-layer grammar | the doctests of `with_cpu_engine` and `CpuEngine::uninit_output`, and `tests/run-extension-authoring-fixture.sh` (the `fixture.pooled.v1` family takes its output from the caller's pool through both and checks pool return) | kept |
| E27 | retained | `tenferro_cpu::validate_cpu_host_read`<br>`tenferro_cpu::validate_cpu_host_write` | CPU host-admission checks for extension kernels (`validate_cpu_host_read`, `validate_cpu_host_write`) | provider helper \| free function | `tenferro_cpu::dot_runtime` | an extension that runs its own CPU kernel on `TensorRead` / `TensorWrite` operands applies the CPU admission rule (the payload must be host memory; no implicit transfer or synchronization) with the same error as the built-in CPU operations; they validate operands and are not tensor operations of the grammar. They were `#[doc(hidden)]` and become documented so `tenferro-einsum` and out-of-tree extensions use only the public API (#2694); no signature changed | tenferro-cpu `tests/integration/host_admission.rs` and the doctests of both functions | kept while extension crates run CPU kernels on borrowed operands |
| E28 | retained | `tenferro_runtime::PreparedOperationExecutor`<br>`tenferro_runtime::PreparedOperationExecutor::execute`<br>`tenferro_runtime::PreparedOperationExecutor::execute_into`<br>`tenferro_runtime::PreparedOperationExecutor::execute_on_borrowed_engine`<br>`tenferro_runtime::PreparedOperationExecutor::supports_borrowed_engine`<br>`tenferro_runtime::PreparedOperationExecutor::destination_modes` | the execution bridge an extension provider attaches to a prepared operation (`PreparedOperationExecutor`, held as `PreparedOperationExecutorHandle`) | provider contract \| trait | `tenferro_runtime::runtime::contract::capability` | an extension-implementor contract, not the user grammar: the runtime calls these methods when it runs a prepared plan built with `PreparedOperationPlan::executable`, and the methods are implemented by `define_extension_runtime!` or by hand (`tenferro-ext-tropical`, `tenferro-ext-sparse`); it was `#[doc(hidden)]` and becomes documented so out-of-tree extensions use only the public API (#2694); no signature changed | tenferro-runtime `src/runtime/tests/capability.rs`, `tests/integration/runtime_preparation_api.rs` and the doctests of `PreparedOperationExecutor` and `PreparedOperationExecutorHandle` | kept while extension providers hand executable plans back to the runtime |
| E29 | retained | `tenferro_gpu::cuda::upload_tensor`<br>`tenferro_gpu::cuda::download_tensor` | explicit CUDA host-device tensor transfer entry points (`upload_tensor`, `download_tensor`) | device transfer \| free function | `tenferro_gpu::cuda::transfer` | explicit host-to-device and device-to-host transfer functions on a `CudaRuntime` (no implicit transfer in tenferro); already documented in the CUDA guides and raw-session examples, previously `#[doc(hidden)]` and now documented as public API so extension crates, tests, and benchmarks use only the public API (#2694 step 3); no signature changed | tenferro-gpu `src/cuda/transfer.rs` doctests and CUDA transfer integration tests | kept while explicit CUDA runtime transfers are exposed as free functions |
| E30 | retained | `tenferro_tensor::backend::read_owned_tensor`<br>`tenferro_tensor::backend::accumulate_dot_result_into` | backend and extension implementor helpers (`read_owned_tensor`, `accumulate_dot_result_into`) | provider helper \| free function | `tenferro_tensor::backend` | implementor helpers for backends and extension crates: `read_owned_tensor` rejects borrowed views consistently when an operation only supports owned tensors, and `accumulate_dot_result_into` applies BLAS-style `alpha * dot + beta * out` accumulation into a host `TensorWrite`; they are provider utilities, not tensor operations of the three-layer grammar, and were `#[doc(hidden)]` before #2694 | tenferro-tensor `tests/backend_extension_helpers.rs` and the doctests of both functions | kept while backends and extension crates share these helper contracts |
| E31 | retained | `tenferro_tensor::Error::out_of_memory`<br>`tenferro_tensor::Error::requested_bytes` | typed out-of-memory error constructor and size accessor on `tenferro_tensor::Error` (`Error::out_of_memory`, `Error::requested_bytes`) | error \| diagnostic | `tenferro_tensor::error` | typed out-of-memory error constructor and requested-size accessor added for #3126 next to `Error::runtime_state_source` and `Error::kind`, so callers can classify and recover from device or host OOM without depending on a backend crate; error construction and inspection are not tensor operations of the three-layer grammar | tenferro-tensor `tests::types_tests::out_of_memory_has_its_own_kind_and_requested_size`, tenferro-gpu `cuda::tests::oom_classification`, and the doctests of both methods | kept |
| E32 | retained | `tenferro_gpu::cuda::CudaRuntime::memory_info` | device and runtime memory snapshot on a CUDA runtime (`CudaRuntime::memory_info` returning `CudaMemoryInfo`) | device observability \| inherent method | `tenferro_gpu::cuda::runtime` | accepted in #3125: a caller that splits work to fit device memory reads device-wide free and total bytes (`cuMemGetInfo`) beside this runtime's live, allocator-used and allocator-reserved bytes, through a narrow `#[non_exhaustive]` struct instead of the whole `t4a_cuda_runtime::Stats` that `CudaRuntime::stats` returns; a snapshot query, not a tensor operation of the three-layer grammar | tenferro-gpu `tests/seam_runtime.rs::memory_info_reports_the_device_and_counts_a_live_allocation` (CUDA device test) and the doctests of `CudaRuntime::memory_info` and `CudaMemoryInfo` | kept |
| E33 | retained | `tenferro_runtime::execute_fusible_body` | the standalone kernel of an extension's fusible body (`tenferro_runtime::extension::execute_fusible_body`) | extension interop \| provider helper | `tenferro_runtime::extension` | #3181 (D4): an extension that declares `ExtensionOp::fusible_body` runs the same body through this helper when the op executes standalone, so the standalone result and the planner's fused splice are bit-identical; an extension-implementor helper called from `ExtensionRuntime` kernels, not a tensor operation of the three-layer grammar | tenferro-runtime `src/fusible_body/tests.rs`, `tests/integration/extension_fusible_body.rs`, `tests/run-extension-authoring-fixture.sh` and the doctest of `execute_fusible_body` | kept while extensions declare fusible bodies |
| E34 | retained | `tenferro_gpu::cuda::raw::Session::tensor_write` | checked device span of a borrowed `TensorWrite` for a raw CUDA session (`Session::tensor_write`) | raw CUDA interop \| borrowed destination | `tenferro_gpu::cuda::raw` | the checked bridge from a caller's borrowed destination, an owned tensor or a compact view at any offset, to the device pointer a vendor call writes through (#3025); `Session::tensor_mut` takes only a whole owned `TypedTensor`. The span borrows the `TensorWrite` exclusively; host, foreign-runtime, wrong-dtype and noncompact data are refused; not a tensor operation of the three-layer grammar | tenferro-gpu `tests/seam_raw.rs` (`tensor_write_spans_an_owned_tensor_and_only_the_window_of_an_offset_view`, `tensor_write_refuses_noncompact_wrong_dtype_host_and_foreign_destinations`) and the `Session::tensor_write` doctests (an executable one and `compile_fail,E0499`) | kept |
| E35 | retained | `tenferro_cpu::with_materialized_tensor_read`<br>`tenferro_cpu::reshape_tensor`<br>`tenferro_cpu::ContractionWorkspaces::with_scratch` | the host-side steps around a CPU provider call: materializing a strided read (`with_materialized_tensor_read`), reshaping a compact tensor on the operation's placement (`reshape_tensor`), and borrowing typed N-ary scratch from the caller's workspace store (`ContractionWorkspaces::with_scratch`) | provider helper \| free function | `tenferro_cpu::provider, tenferro_cpu::contraction` | #3199: an extension kernel that runs its own CPU numerical work needs the same two host steps a built-in CPU provider takes around a vendor call, plus the scratch its planner needs, without a private crate dependency; the three were `#[doc(hidden)]` and are now documented so out-of-tree extensions and tenferro-linalg call only the public API (no signature changed). They operate on an already-entered exec bundle and pool, or on a caller-owned workspace store, so none of them is a tensor operation of the three-layer grammar: they take no destination and no options of their own | the doctests of `with_materialized_tensor_read` and `ContractionWorkspaces::with_scratch`, tenferro-cpu `src/tests/cpu_tests/reshape_tensor_pool.rs` and the `src/contraction/workspaces.rs` tests, and tenferro-linalg `tests/integration/cpu_linalg_source_contract.rs::public_cpu_linalg_read_methods_keep_one_operation_entry` (the vector right-hand-side solve reshapes through `tenferro_cpu::reshape_tensor`) | kept while extension kernels and tenferro-linalg take these host steps through the public CPU surface |
| E36 | retained | `tenferro_runtime::api_ops` | the `api_ops!` registry macro re-exported from `tenferro_runtime::extension` | extension authoring \| macro re-export | `tenferro_runtime::extension` | #3199: an operation-family crate declares its registry through the macro, so the macro is published from the runtime instead of the internal `tenferro-internal-extension-macros` crate that einsum, fft and linalg used to depend on; a macro re-export is not a function of the runtime and has no operation shape of the grammar, and it is the declaration form the grammar check itself reads | the registry macro tests of `tenferro-internal-extension-macros` (`tests/api_ops.rs`), the registry tests of each family crate, and `scripts/check-api-added-names.py` reading the registries it expands | kept while the family crates and out-of-tree extensions declare their registries through `tenferro_runtime::extension::api_ops` |
| E37 | retained | `tenferro_tensor::BackendStorage::is_read_only`<br>`tenferro_tensor::Error::read_only_storage`<br>`tenferro_tensor::TensorWrite::is_read_only`<br>`tenferro_tensor::TensorWrite::ensure_writable` | the read-only write-admission contract for borrowed or read-only-exported storage (`BackendStorage::is_read_only`, the `Error::read_only_storage` constructor, and `TensorWrite`'s read-only query and admission check) | provider contract \| write admission | `tenferro_tensor::memory, tenferro_tensor::error, tenferro_tensor::types::erased::read_write` | Distinct from `as_read_only`: #3198: every CUDA write path (destinations, accumulators, pending uploads, raw `tensor_mut` and `tensor_write`) must reject a read-only borrowed or export-shared allocation before any write or vendor call with one typed error. These four items are the shared admission vocabulary across tenferro-tensor and tenferro-gpu, not tensor operations of the three-layer grammar; `is_read_only` is the write-admission query, not the read-side `as_read_only` accessor | tenferro-tensor `tests::types_tests::read_only_write_targets_are_refused_for_owners_and_views` and the doctests of the new methods; tenferro-gpu write paths compile against the same check | kept while tenferro-gpu and extension providers share read-only write admission |
| E38 | retained | `tenferro_cpu::CpuEngine::try_new`<br>`tenferro_cpu::TeamReservationError::requested_width`<br>`tenferro_cpu::TeamReservationError::elapsed`<br>`tenferro_cpu::TeamReservationError::reason`<br>`tenferro_cpu::TeamReservationError::into_pool` | fallible CPU engine constructor (`CpuEngine::try_new`) and typed team-reservation error inspection and pool recovery (`TeamReservationError::requested_width`, `elapsed`, `reason`, `into_pool`) | engine construction \| diagnostic error | `tenferro_cpu::engine` | Distinct from `new`: #3159: `CpuEngine::new` remains infallible and best-effort (emitting a stderr diagnostic and falling back to serial execution when a multi-worker pool cannot be reserved within the 10-second retry budget), while `CpuEngine::try_new` provides the opt-in fallible constructor that returns `TeamReservationError` with the pool intact (`into_pool`) instead of falling back; engine construction and error inspection are not tensor operations of the three-layer grammar | tenferro-cpu `engine::tests::cpu_engine_try_new_*` and the doctests of `CpuEngine::try_new` and `TeamReservationError` | kept |
| E39 | retained | `tenferro_cpu::CpuEngine::per_numa_node`<br>`tenferro_cpu::CpuEngine::topology`<br>`tenferro_cpu::PerNumaNodeOptions::new`<br>`tenferro_cpu::PerNumaNodeOptions::with_topology`<br>`tenferro_cpu::PerNumaNodeOptions::with_cpus`<br>`tenferro_cpu::PerNumaNodeOptions::with_max_threads_per_node`<br>`tenferro_cpu::PerNumaNodeOptions::with_stack_size`<br>`tenferro_cpu::PerNumaNodeOptions::with_plan_cache`<br>`tenferro_cpu::PerNumaNodeOptions::with_batch_policy` | per-NUMA-node CPU engine construction (`CpuEngine::per_numa_node`, `PerNumaNodeOptions` builder setters) and pool topology inspection (`CpuEngine::topology`) | engine construction \| placement configuration | `tenferro_cpu::engine, tenferro_cpu::engine::numa` | #2900: builds one `CpuEngine` per NUMA node from `threadteam::Topology::nodes()` and `PoolBuilder::cpus` with `ProcBind::Close`, failing as a whole with `PerNumaNodeError::UnclassifiedCpus` if any CPU is unclassified, and exposes each engine's restricted pool topology via `CpuEngine::topology`; these are CPU engine lifecycle and configuration helpers, not tensor operations of the three-layer grammar | tenferro-cpu `engine::numa::tests` (injected 4-node topology, unequal node widths, unclassified CPUs error, one-node host equivalence) and the doctests of `CpuEngine::per_numa_node`, `CpuEngine::topology`, `PerNumaNodeOptions`, and `PerNumaNodeError` | kept |
| E40 | retained | `tenferro_cpu::CpuEngine::extension_cache_limits`<br>`tenferro_cpu::CpuEngine::set_extension_cache_limits`<br>`tenferro_gpu::cuda::CudaEngine::extension_cache_limits`<br>`tenferro_gpu::cuda::CudaEngine::set_extension_cache_limits`<br>`tenferro_runtime::ExtensionCacheStore::over_limit_insertions` | engine-level extension-cache retention limits (`CpuEngine` and `CudaEngine` `extension_cache_limits`/`set_extension_cache_limits`) and the dropped-insertion counter on the store (`ExtensionCacheStore::over_limit_insertions`) | engine configuration \| cache control | `tenferro_cpu::engine, tenferro_gpu::cuda::engine, tenferro_runtime::extension_cache` | #3233: the extension cache store's retained-byte bound is an engine option next to `CpuEngine::set_buffer_pool_limit_bytes`, so callers configure it in one call instead of take/set/restore; the store also reports an insertion dropped because the entry alone exceeds the byte bound through its return value and dedicated counter. Cache configuration and diagnostics are not tensor operations of the three-layer grammar | tenferro-cpu `engine::tests::extension_cache_limits_shrink_evicts_immediately` and `extension_cache_limits_set_while_lent_apply_on_restore`, tenferro-gpu `tests/seam_runtime.rs::extension_cache_limits_set_read_and_shrink`, tenferro-runtime `extension_cache::tests::over_limit_insertion_is_reported_and_counted`, and the doctests of the five methods | kept while the extension cache limits and dropped-insertion counter are engine/store configuration |
| E41 | retained | `tenferro_runtime::CorePrepareContext::widen_for`<br>`tenferro_runtime::MinimumInputRequirements::new`<br>`tenferro_runtime::MinimumInputRequirements::with_dtype`<br>`tenferro_runtime::MinimumInputRequirements::with_rank`<br>`tenferro_runtime::MinimumInputRequirements::with_concrete_dimensions`<br>`tenferro_runtime::MinimumInputRequirements::with_layout`<br>`tenferro_runtime::Prepared::retained_bytes` | runtime preparation specialization widening (`CorePrepareContext::widen_for`, `MinimumInputRequirements` builder methods) and prepared-handle memory accounting (`Prepared::retained_bytes`) | provider contract \| runtime observability | `tenferro_runtime::runtime::contract::capability, tenferro_runtime::runtime::contract::specialization, tenferro_runtime::runtime::machinery::execution` | Distinct from `with_raw`: #3312: core adapters request widening of the single program-wide specialization projection via `CorePrepareContext::widen_for(MinimumInputRequirements)` instead of cloning a per-operation projection, and `Prepared::retained_bytes` reports the logical bytes a prepared handle keeps alive for cache accounting; these are runtime preparation contract and memory-accounting helpers, not tensor operations of the three-layer grammar, and `MinimumInputRequirements::with_rank` sets rank-specialization requirements rather than entering a CUDA raw session (`with_raw`) | tenferro-runtime `runtime::tests::specialization`, `runtime::tests::engine::prepared_retained_bytes_counts_input_keys_projection_once_and_lazy_light_program`, `tests/preparation_scaling.rs`, tenferro-ad `eager::tests::eager_prepared_derivative_cache_*`, and the doctests of `MinimumInputRequirements`, `CorePrepareContext::widen_for`, and `Prepared::retained_bytes` | kept |

<!-- api-ops:core:end -->

<!-- api-ops:einsum:begin -->
## einsum

| Op | concrete | concrete_tensordot | traced | traced_tensordot | eager | Suffixes |
|---|---|---|---|---|---|---|
| `einsum` | EinsumOps | — | TracedEinsumOps | — | EagerEinsumOps | `einsum`, `einsum_with`, `einsum_into` (overwrite, accumulate, scaled) |
| `einsum_at` | EinsumOps | — | — | — | EagerEinsumOps | `einsum_at`, `einsum_at_with` |
| `tensordot` | — | TensordotOps | — | TracedTensordotOps | EagerEinsumOps | `tensordot` |

### einsum

Einstein summation over N inputs: contract, trace, transpose, reduce and broadcast as the spec says.

- Options: `EinsumOptions`
- Output: `V`
- Dtypes: Every input has the same dtype (any numeric dtype the backend supports); the result has it too.
- Layout: Strided inputs are read in place by the contraction kernels (any strides, including transposed and negative-stride views); an operand that a kernel cannot read is packed once into a compact buffer of the same placement and dtype. A two-input contraction that maps to one dot_general writes straight into the destination. Inputs stay on their device. `_into` checks the destination's dtype and shape before any write; `Accumulate` and `Scaled` read the destination, `Overwrite` and `Scaled` with `beta = 0` never read it.
- Errors: `Validation`, `Unsupported`, `RuntimeState`
- Omissions:
  - `_into` is concrete only: traced and eager results are new values
  - lanes (`CpuEngine::with_lanes`): einsum is unsupported in a lane
  - `Scaled` needs `alpha` and `beta` of the input dtype

### einsum_at

Sampled einsum (#2675): the contraction evaluated only at the given output configurations, `Y[rest..., s] = T[rest..., c_s]`, without forming `T`; one-shot prepare-and-execute of `SampledEinsumPlan`.

- Options: `crate::SampleOptions`
- Output: `V`
- Dtypes: Every input has the same dtype (any numeric dtype the backend supports); the result has it too.
- Layout: The result is `[rest..., n]`: the non-sampled output labels in output order, then one axis over the samples in the given order (duplicates allowed). Each tree node keeps one row per distinct partial configuration; row pairs are gathered with `index_select` and contracted in chunks of at most `max_chunk_elements`, each chunk written into a window of the step result on the concrete layer. Inputs stay on their device. Eager gradients are those of a function of the sampled outputs only, not of the full contraction.
- Errors: `Validation`, `Unsupported`, `RuntimeState`
- Omissions:
  - traced: the plan depends on the sample values; deferred to execution-time planning (#2552 grammar, #2707 sub-programs)
  - `_into`: the result is a new value
  - repeated labels within one operand and broadcast labels are rejected in v0
  - the gather-free v1 of #2675

### tensordot

Contract `a` with `b` over the given axis pairs (or the last/first `n` axes); free axes of `a` come first.

- Options: none
- Output: `V`
- Dtypes: `a` and `b` have the same dtype; the result has it too.
- Layout: Lowered to one dot_general, which reads strided operands in place; an operand that the provider cannot read is packed once into a compact buffer of the same placement and dtype.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): tensordot is unsupported in a lane

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E15 | retained | `tenferro_einsum::SampledEinsumPlan::report`<br>`tenferro_einsum::SampledEinsumPlan::output_shape`<br>`tenferro_einsum::SampledEinsumPlan::execute_with_stats`<br>`tenferro_einsum::SampledEinsumPlan::execute_eager`<br>`tenferro_einsum::SampledEinsumPlan::execute_eager_with_stats`<br>`tenferro_einsum::SampledEinsumPlan::cpu_cache_stats` | the sampled einsum plan (#2675): its pre-execution report (per-node \|P_v\|, flops, peaks), measured execution, eager execution on a session and cache inspection | plan owner \| inherent method | `tenferro_einsum::sampled` | the primary sampled-einsum entry plans along an explicit or resolved contraction path, and its report is only meaningful for that plan; the plan depends on sample values, so it is held by the caller to rerun the same samples on new operand values (each optimisation step) on the concrete layer or on an eager session; `einsum_at` is the one-shot derived spelling | the doctests of every method, `tests/integration/sampled_einsum.rs` (random networks against dense, measured peak equals planned peak, warm rerun prepares no plans) and `tests/integration/sampled_einsum_ad.rs` (gradients against the dense route on the same eager tape) | kept while sampling is a separate plan; revisit when the traced spelling lands |
| E14 | retained | `tenferro_einsum::SlicedEinsumPlan::report`<br>`tenferro_einsum::SlicedEinsumPlan::slice_count`<br>`tenferro_einsum::SlicedEinsumPlan::execute_range_into`<br>`tenferro_einsum::SlicedEinsumPlan::cpu_cache_stats`<br>`tenferro_einsum::SlicedEinsumPlan::cpu_arena_elements` | the sliced einsum plan (#2676): its pre-execution report, the slice-range partitioning hook and its cache and arena inspection | plan owner \| inherent method | `tenferro_einsum::sliced` | a sliced plan is a planning artifact whose slice count and per-slice cost must be readable before execution, and whose slices a caller partitions by id; `prepare`, `execute` and `execute_into` follow the concrete plan grammar (inputs, exec, dest), and `execute_range_into` adds only the slice range before `exec` | the doctests of every method, `tests/integration/sliced_einsum.rs` (ranges, Dest modes, cache reuse) and `tests/sliced_memory.rs` (arena and heap high-water against the plan) | kept while slicing is a separate opt-in plan; revisit if traced or eager slicing lands |
| E07 | retired | `tenferro_einsum::TraceContextEinsumExt::einsum`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_notation`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_subscripts`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_with`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_notation_with`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_subscripts_with` | einsum entries that took and returned TraceValue on a `&mut TraceContext` | legacy \| trait | `tenferro_einsum::traced` | retired: replaced by TracedEinsumOps for TraceContext (`trace.einsum(&[&t1, &t2], spec)`), which takes and returns TracedTensor (#2552 decision 4) | retired: a temporary old-vs-new test recorded the same values before removal (#2552 S4) | met: the trait was removed in #2552 S4 |

<!-- api-ops:einsum:end -->

<!-- api-ops:fft:begin -->
## fft

| Op | concrete | traced | eager | Suffixes |
|---|---|---|---|---|
| `fft` | FftOps | TracedFftOps | EagerFftOps | `fft`, `fft_with`, `fft_into` (overwrite) |
| `ifft` | FftOps | TracedFftOps | EagerFftOps | `ifft`, `ifft_with`, `ifft_into` (overwrite) |
| `rfft` | FftOps | TracedFftOps | EagerFftOps | `rfft`, `rfft_with`, `rfft_into` (overwrite) |
| `irfft` | FftOps | TracedFftOps | EagerFftOps | `irfft`, `irfft_with`, `irfft_into` (overwrite) |
| `fftn` | FftOps | TracedFftOps | EagerFftOps | `fftn`, `fftn_with`, `fftn_into` (overwrite) |
| `ifftn` | FftOps | TracedFftOps | EagerFftOps | `ifftn`, `ifftn_with`, `ifftn_into` (overwrite) |
| `rfftn` | FftOps | TracedFftOps | EagerFftOps | `rfftn`, `rfftn_with`, `rfftn_into` (overwrite) |
| `irfftn` | FftOps | TracedFftOps | EagerFftOps | `irfftn`, `irfftn_with`, `irfftn_into` (overwrite) |
| `r2r` | FftOps | TracedFftOps | EagerFftOps | `r2r`, `r2r_with`, `r2r_into` (overwrite) |
| `r2rn` | FftOps | TracedFftOps | EagerFftOps | `r2rn`, `r2rn_with`, `r2rn_into` (overwrite) |
| `dht` | FftOps | TracedFftOps | EagerFftOps | `dht`, `dht_with`, `dht_into` (overwrite) |
| `dhtn` | FftOps | TracedFftOps | EagerFftOps | `dhtn`, `dhtn_with`, `dhtn_into` (overwrite) |

### fft

One-axis discrete Fourier transform along `axis` (default the last axis).

- Options: `FftOptions`
- Output: `C`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is complex (Complex32 for f32/Complex32 inputs, Complex64 otherwise); a real input is transformed as a complex one with zero imaginary part.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### ifft

One-axis inverse discrete Fourier transform along `axis`.

- Options: `FftOptions`
- Output: `C`
- Dtypes: `a`: Complex32 or Complex64. The result has the dtype of `a`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### rfft

One-axis transform of a real signal, returning the one-sided spectrum.

- Options: `FftOptions`
- Output: `C`
- Dtypes: `a`: f32 or f64. The result is the one-sided complex spectrum (Complex32 or Complex64) of length `n / 2 + 1` along `axis`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### irfft

Inverse of `rfft`: a one-sided spectrum back to a real signal.

- Options: `FftOptions`
- Output: `R`
- Dtypes: `a`: Complex32 or Complex64 (a one-sided spectrum). The result is real (f32 or f64); its length along `axis` is `n`, by default `2 * (m - 1)`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### fftn

N-dimensional discrete Fourier transform over `axes` (default every axis).

- Options: `FftnOptions`
- Output: `C`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is complex, as for `fft`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### ifftn

N-dimensional inverse discrete Fourier transform over `axes`.

- Options: `FftnOptions`
- Output: `C`
- Dtypes: `a`: Complex32 or Complex64. The result has the dtype of `a`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### rfftn

N-dimensional transform of a real signal; the last transformed axis is one-sided.

- Options: `FftnOptions`
- Output: `C`
- Dtypes: `a`: f32 or f64. The result is complex; the last transformed axis is one-sided (`n / 2 + 1`).
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### irfftn

Inverse of `rfftn`.

- Options: `FftnOptions`
- Output: `R`
- Dtypes: `a`: Complex32 or Complex64. The result is real (f32 or f64); the last transformed axis has length `2 * (m - 1)` unless `shape` says otherwise.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### r2r

One-axis real-to-real discrete cosine or sine transform (DCT/DST I-IV) along `axis`.

- Options: `R2rOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans and scratch fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an R2R transform on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### r2rn

N-dimensional separable real-to-real transform (DCT/DST I-IV) over `axes`.

- Options: `R2rnOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans, scratch and multi-axis intermediates fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. The transform runs one one-axis R2R transform per axis with per-axis scaling.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an R2R transform on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### dht

One-axis discrete Hartley transform (FFTW `DHT`) along `axis`.

- Options: `DhtOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans and scratch fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): a DHT on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### dhtn

N-dimensional separable discrete Hartley transform (product of 1D DHTs) over `axes`.

- Options: `DhtnOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans, scratch and multi-axis intermediates fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. The transform is the separable product of 1D DHTs along each resolved axis.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): a DHT on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E01 | retained | `tenferro_fft::EagerFftOps::fft_in_place`<br>`tenferro_fft::EagerFftOps::ifft_in_place`<br>`tenferro_fft::EagerFftInPlaceError` | consuming eager FFTs that reuse the input storage | in-place \| consuming | `tenferro_fft::eager_in_place` | an FFT of a large compact complex tensor can reuse its storage; the grammar's `_into` writes to a separate destination and cannot express a consumed input | src/api/tests/registry.rs: a length change and a real input are Rejected with the input returned unchanged; an accepted call equals the out-of-place fft bit for bit | a consuming `Dest` form in the grammar |
| E02 | retained | `tenferro_fft::FftExecutor::fft_with`<br>`tenferro_fft::FftExecutor::fft_into`<br>`tenferro_fft::FftExecutor::ifft_with`<br>`tenferro_fft::FftExecutor::ifft_into`<br>`tenferro_fft::FftExecutor::rfft_with`<br>`tenferro_fft::FftExecutor::rfft_into`<br>`tenferro_fft::FftExecutor::irfft_with`<br>`tenferro_fft::FftExecutor::irfft_into`<br>`tenferro_fft::FftExecutor::fftn_with`<br>`tenferro_fft::FftExecutor::fftn_into`<br>`tenferro_fft::FftExecutor::ifftn_with`<br>`tenferro_fft::FftExecutor::ifftn_into`<br>`tenferro_fft::FftExecutor::rfftn_with`<br>`tenferro_fft::FftExecutor::rfftn_into`<br>`tenferro_fft::FftExecutor::irfftn_with`<br>`tenferro_fft::FftExecutor::irfftn_into`<br>`tenferro_fft::FftExecutor::r2r_with`<br>`tenferro_fft::FftExecutor::r2r_into`<br>`tenferro_fft::FftExecutor::r2rn_with`<br>`tenferro_fft::FftExecutor::r2rn_into`<br>`tenferro_fft::FftExecutor::dht_with`<br>`tenferro_fft::FftExecutor::dht_into`<br>`tenferro_fft::FftExecutor::dhtn_with`<br>`tenferro_fft::FftExecutor::dhtn_into`<br>`tenferro_fft::FftExecutor::new`<br>`tenferro_fft::FftExecutor::plan_cache`<br>`tenferro_fft::FftExecutor::plan_cache_mut`<br>`tenferro_fft::FftExecutor::cache_stats`<br>`tenferro_fft::FftExecutor::clear_cache` | the caller-owned FFT plan cache and its transforms | cache owner | `tenferro_fft` | the receiver is the plan cache, not the input; the transforms take the input, the options and the engine in grammar order | src/api/tests/registry.rs: every `_with` equals the `FftOps` result bit for bit and fills the caller's plan cache, and every `AsView` input form gives the owned input's shape, dtype and bits while reusing its warmed plans | plan caches owned by the engine for every caller |
| E20 | retained | `tenferro_fft::R2rKind::inverse_kind`<br>`tenferro_fft::R2rKind::checked_logical_dft_len`<br>`tenferro_fft::R2rOptions::kind`<br>`tenferro_fft::R2rOptions::n`<br>`tenferro_fft::R2rOptions::axis`<br>`tenferro_fft::R2rOptions::norm`<br>`tenferro_fft::R2rnOptions::shape`<br>`tenferro_fft::R2rnOptions::axes`<br>`tenferro_fft::R2rnOptions::norm`<br>`tenferro_fft::DhtOptions::n`<br>`tenferro_fft::DhtOptions::axis`<br>`tenferro_fft::DhtOptions::norm`<br>`tenferro_fft::DhtnOptions::shape`<br>`tenferro_fft::DhtnOptions::axes`<br>`tenferro_fft::DhtnOptions::norm` | R2R/DHT options builders and R2rKind helpers | options and spec helpers | `tenferro_fft::options, tenferro_fft::spec` | inherent builder setters on #[non_exhaustive] R2R/DHT options structs and R2rKind mathematical helpers (#2651, #3017) | doctests on R2rKind, R2rOptions, R2rnOptions, DhtOptions, DhtnOptions and tests/r2r_dht.rs | none; permanent options and spec surface |
| E21 | retained | `tenferro_fft::R2rnOptions::kinds` | per-axis R2rKind list setter on R2rnOptions | options builder | `tenferro_fft::options` | Distinct from `kind`: sets the per-axis Vec<R2rKind> on N-dimensional R2rnOptions, distinct from single-axis R2rOptions::kind (#2651, #3017) | doctest on R2rnOptions::kinds and tests/r2r_dht.rs | none; permanent options surface |
| E22 | retained | `tenferro_fft::FftPlanSpec::r2r_norm` | R2R/DHT normalization accessor on FftPlanSpec | spec accessor | `tenferro_fft::spec` | Distinct from `rms_norm`: returns the Option<R2rNorm> normalization convention on FftPlanSpec for R2R/DHT plans, unrelated to neural-network rms_norm (#2651, #3017) | doctest on FftPlanSpec::r2r_norm and tests/r2r_dht.rs | none; permanent spec surface |
| E23 | retained | `tenferro_fft::FftExecutor::fftn_in_place`<br>`tenferro_fft::FftExecutor::ifftn_in_place`<br>`tenferro_fft::FftExecutor::fft_in_place`<br>`tenferro_fft::FftExecutor::ifft_in_place`<br>`tenferro_fft::FftExecutor::r2r_in_place`<br>`tenferro_fft::FftExecutor::dht_in_place` | C2C FFTs, R2R (DCT/DST I-IV) and DHT transforms that overwrite a caller's borrowed CPU buffer, axis by axis (#2985, #3100); the C2C ones also overwrite a borrowed CUDA buffer (#3025) | in-place \| cache owner | `tenferro_fft::executor_in_place` | Distinct from `fft_in_place`: not the consuming eager E01 `fft_in_place`: these borrow a `TensorWrite` (owned tensor or a compact view at an offset), need no autodiff, accept `n`/`shape` equal to the extents, and transform in place without caller-side staging or `_into` intermediates | tests/fft_in_place.rs: pinned numpy.fft values and direct R2R/DHT formulas, parity with `_into` on serial and parallel grids (leading and strided axes, real and complex, length-1 and empty batches), view offset spans, validation before any write; tests/in_place_allocations.rs: no whole-batch staging cold, zero allocations warmed (including length-1 FFTW DCT-II); tests/fftw.rs: native FFTW execution and parity; tests/cuda_fft/in_place.rs: CUDA parity with the CPU result and `_into`, view spans, refusals, plan separation, no grid-sized reservation | a borrowed in-place `Dest` form in the grammar |
| E24 | retained | `tenferro_fft::Fftw::installed`<br>`tenferro_fft::Fftw::planning`<br>`tenferro_fft::Fftw::threads` | FFTW provider and its configured settings (#3043) | provider metadata | `tenferro_fft::fftw` | Distinct from `install`: `installed` reads the current provider without installing one; its getters return configuration, not tensor operations | tests/fftw.rs: installed_reports_the_current_provider_settings | none; provider metadata is outside the operation grammar |

<!-- api-ops:fft:end -->

<!-- api-ops:eager_ad:begin -->
## eager_ad

| Op | eager | Suffixes |
|---|---|---|
| `grad` | described | `grad` |
| `vjp` | described | `vjp` |
| `jvp` | described | `jvp` |
| `backward` | described | `backward` |
| `detach` | described | `detach` |
| `duplicate_value` | described | `duplicate_value` |
| `constant_from` | described | `constant_from` |
| `constant_from_host` | described | `constant_from_host` |
| `variable_from` | described | `variable_from` |
| `erfc` | described | `erfc` |
| `xlogy` | described | `xlogy` |

### grad

Gradient of a scalar eager output with respect to an eager tensor; returns a composable eager tensor and touches no gradient slot.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::grad(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: See the method documentation.
- Layout: Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.
- Errors: `ContextMismatch`, `NonScalarGrad`, `Validation`, `UnsupportedAdRule`
- Omissions:
  - concrete: not available (no AD); traced: `AdContext::grad`/`vjp`/`jvp` build a graph and take no engine

### vjp

Reverse-mode vector-Jacobian product of eager tensors; touches no gradient slot.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::vjp(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: See the method documentation.
- Layout: Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.
- Errors: `ContextMismatch`, `Validation`, `UnsupportedAdRule`
- Omissions:
  - concrete: not available (no AD); traced: `AdContext::grad`/`vjp`/`jvp` build a graph and take no engine

### jvp

Forward-mode Jacobian-vector product of eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::jvp(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: See the method documentation.
- Layout: Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.
- Errors: `ContextMismatch`, `Validation`, `UnsupportedAdRule`
- Omissions:
  - concrete: not available (no AD); traced: `AdContext::grad`/`vjp`/`jvp` build a graph and take no engine

### backward

Reverse-mode AD from a scalar eager output: accumulates into the `grad()` slots of the reachable tracked leaves and returns nothing; the first gradient of a leaf is moved into its slot.

- Options: none
- Output: `()`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::backward(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<()>`
- Dtypes: See the method documentation.
- Layout: Reads the retained values of the operands; the derivative program is prepared and run on the session's engine. Every eager operand and seed is checked against the session's runtime before any value is materialized or any gradient slot is written.
- Errors: `ContextMismatch`, `NonScalarGrad`, `Validation`, `RuntimeState`, `UnsupportedAdRule`
- Omissions:
  - concrete and traced: not available; traced code differentiates with `AdContext::grad` and has no gradient slots

### detach

Detach an eager tensor from the reverse graph: same value and runtime, no gradient flow.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::detach(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: See the method documentation.
- Layout: Copies the retained value once through the session's engine (`to_contiguous_read`), at the same placement and dtype.
- Errors: `ContextMismatch`, `TensorRuntime`, `RuntimeState`
- Omissions:
  - concrete and traced: not available; cross-runtime import is `duplicate_value` in the source session plus `constant_from` in the target session

### duplicate_value

Copy an eager value into an independent owned `Tensor` (the one owned-copy spelling; `EagerTensor::into_value` consumes without copying).

- Options: none
- Output: `Tensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::duplicate_value(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_tensor::types::Tensor>`
- Dtypes: See the method documentation.
- Layout: Copies the retained value once through the session's engine (`to_contiguous_read`), at the same placement and dtype.
- Errors: `ContextMismatch`, `TensorRuntime`, `RuntimeState`
- Omissions:
  - concrete and traced: not available

### constant_from

Import a tensor the engine can read as an untracked eager leaf.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::constant_from(&mut self, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: See the method documentation.
- Layout: The input is read through the session's engine, so a device-resident or strided tensor the engine can read becomes a leaf without a host round trip.
- Errors: `TensorRuntime`, `RuntimeState`
- Omissions:
  - concrete and traced: not available; `EagerRuntime::constant_from` is the engine-free form for owned host tensors (E12)

### constant_from_host

Upload a host tensor to the session's backend and import it as an untracked eager leaf.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::constant_from_host(&mut self, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: See the method documentation.
- Layout: Uploads the host tensor once through the session's engine (`upload_host_tensor`); a host copy on a CPU runtime.
- Errors: `TensorRuntime`, `RuntimeState`
- Omissions:
  - concrete and traced: not available

### variable_from

Import a tensor the engine can read as a trainable eager leaf.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::variable_from(&mut self, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: See the method documentation.
- Layout: The input is read through the session's engine, so a device-resident or strided tensor the engine can read becomes a leaf without a host round trip.
- Errors: `TensorRuntime`, `RuntimeState`
- Omissions:
  - concrete and traced: not available; `EagerRuntime::variable_from` is the engine-free form for owned host tensors (E12)

### erfc

Elementwise complementary error function on an eager tensor.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::erfc(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: f32 or f64; the result has the input dtype.
- Layout: Executes on the session's engine through `TensorAnalytic::erfc_read` and records the input on the reverse tape when tracked.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::erfc`) and traced (`TracedTensor::erfc`) are registered in the `core` registry

### xlogy

Elementwise x * log(y) with xlogy(0, y) = 0 for non-NaN y on eager tensors, with broadcasting.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::xlogy(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: Both operands share a real float dtype (f32 or f64); the result has that dtype.
- Layout: Executes on the session's engine through `TensorAnalytic::xlogy_read` and records both inputs on the reverse tape when tracked.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::xlogy`) and traced (`TracedTensor::xlogy`) are registered in the `core` registry

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E11 | retained | `pub fn tenferro_ad::EagerSession<'_>::grad_optional(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::EagerTensor>>`<br>`pub fn tenferro_ad::EagerSession<'_>::vjp_optional(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::EagerTensor>>`<br>`pub fn tenferro_ad::EagerSession<'_>::jvp_optional(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::EagerTensor>>`<br>`pub fn tenferro_ad::EagerSession<'_>::backward_with(&mut self, &tenferro_ad::EagerTensor, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<()>` | the inactive-input result form of the eager functional transforms, and the seeded form of eager backward | eager AD \| result form, seed operand | `tenferro_ad::eager` | `_optional` returns `None` for an inactive input instead of an error, an output mode the grammar does not otherwise spell as a suffix; `backward_with(&output, &cotangent)` takes the seed as an operand, not an options value, so it is not the `_with` options form (#2602) | scripts/check-api-registry-conformance.py; tenferro-ad `eager_session_ad_contract` tests (inactive inputs, seeded backward, foreign seeds) | kept while eager AD distinguishes inactive inputs and seeded backward |
| E12 | retained | `pub fn tenferro_ad::EagerRuntime::constant_from(&alloc::sync::Arc<Self>, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`<br>`pub fn tenferro_ad::EagerRuntime::variable_from(&alloc::sync::Arc<Self>, tenferro_tensor::types::Tensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`<br>`pub fn tenferro_ad::EagerTensor::grad(&self) -> tenferro_runtime::error::Result<core::option::Option<tenferro_ad::GradientValue>>`<br>`pub fn tenferro_ad::EagerTensor::into_value(self) -> core::result::Result<tenferro_tensor::types::Tensor, tenferro_ad::IntoValueError<Self>>`<br>`pub fn tenferro_ad::GradientValue::to_tensor(&self, &mut dyn tenferro_tensor::backend::Engine) -> tenferro_runtime::error::Result<tenferro_tensor::types::Tensor>` | engine-free eager leaf import, gradient-slot lookup, consuming value extraction, and the stored-gradient copy | eager value \| engine-free, concrete record | `tenferro_ad::eager` | the runtime constructors import an owned host tensor without an engine and reject device or view inputs (use the session constructors); `grad()` reads a slot and `into_value` moves the allocation out, so neither needs an engine; a `GradientValue` carries no eager-runtime identity and follows the concrete grammar `recv.op(exec)` (#2602) | scripts/check-api-registry-conformance.py; tenferro-ad leaf-construction and into_value tests | kept |
| E13 | retained | `pub fn tenferro_ad::EagerRuntime::with_eager_session<T, E: core::convert::From<tenferro_runtime::error::Error>>(&alloc::sync::Arc<Self>, &mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine, impl core::ops::function::FnOnce(&mut tenferro_ad::EagerSession<'_>) -> core::result::Result<T, E>) -> core::result::Result<T, E>`<br>`pub fn tenferro_ad::EagerSession<'_>::engine(&mut self) -> &mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine`<br>`pub fn tenferro_ad::extension::apply_eager(&mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine, alloc::sync::Arc<dyn tenferro_ops::ext_op::ExtensionOp>, &[&tenferro_ad::EagerTensor]) -> tenferro_runtime::error::Result<alloc::vec::Vec<tenferro_ad::EagerTensor>>` | the eager session boundary, its one engine accessor, and the extension-authoring entry | eager boundary \| lifecycle, accessor, bridge | `tenferro_ad::eager, tenferro_ad::extension` | `with_eager_session` is where the caller's engine enters; `engine()` lends that engine as `&mut dyn ExecutionEngine` (which is also an `Engine`) for AD-free tensor work inside the boundary; `apply_eager` is the extension-authoring entry that opens its own session for an extension op | scripts/check-api-registry-conformance.py; tenferro-ad session-boundary and extension tests | apply_eager moves to an EagerSession method when the extension-authoring facade is revised |
| E14 | retained | `pub fn tenferro_ad::extension::apply_eager_with_targeted_extension_in_session(&mut tenferro_ad::EagerSession<'_>, alloc::sync::Arc<dyn tenferro_ops::ext_op::ExtensionOp>, &[&tenferro_ad::EagerTensor], impl core::ops::function::FnOnce(tenferro_ad::extension::EagerExtensionTarget) -> tenferro_runtime::error::Result<alloc::sync::Arc<dyn tenferro_runtime::runtime::contract::extension::ExtensionModule>>) -> tenferro_runtime::error::Result<alloc::vec::Vec<tenferro_ad::EagerTensor>>`<br>`pub fn tenferro_ad::extension::prepare_eager_in_place_input(&mut tenferro_ad::EagerSession<'_>, &tenferro_ad::EagerTensor, &'static str, impl core::ops::function::FnOnce(tenferro_ad::extension::EagerExtensionTarget) -> tenferro_runtime::error::Result<alloc::sync::Arc<dyn tenferro_runtime::runtime::contract::extension::ExtensionModule>>) -> tenferro_runtime::error::Result<()>`<br>`pub fn tenferro_ad::extension::EagerExtensionTarget::backend_kind(&self) -> tenferro_ad::extension::EagerExtensionBackendKind`<br>`pub fn tenferro_ad::extension::EagerExtensionTarget::engine_id(&self) -> &tenferro_runtime::runtime::contract::identity::EngineId`<br>`pub fn tenferro_ad::extension::EagerExtensionTarget::into_engine_id(self) -> tenferro_runtime::runtime::contract::identity::EngineId` | extension authoring inside a caller's eager session: the targeted execution entry, the in-place admission step, and the placement accessors of `EagerExtensionTarget` | eager boundary \| extension authoring | `tenferro_ad::extension` | Distinct from `backend_id`: #3199: an operation-family crate owns the eager execution of its own extension op, so it needs the entry that runs an op in a session the caller already opened (`apply_eager_with_targeted_extension_in_session`), the admission check an in-place kernel applies before taking storage (`prepare_eager_in_place_input`, which takes the session and refuses a tracked, captured or foreign-runtime input before the module factory runs), and the engine the session granted as a typed target (three accessors on `EagerExtensionTarget`, whose fields are private: `backend_kind` is the backend family an extension switches its module on, distinct from the existing `backend_id`, the identity of one registered backend). They are a session-lifecycle boundary and a placement descriptor, not tensor operations: none has an operand and destination pair of the grammar, and the session already carries the engine | scripts/check-api-registry-conformance.py; tenferro-ad `src/extension/tests.rs` (`eager_extension_targeted_install_and_execution_reuse_the_borrowed_session`, `targeted_session_entry_refuses_a_foreign_session_before_the_factory`, `targeted_session_entry_records_tracked_operands_and_capture`, `in_place_preparation_refuses_a_foreign_session_before_the_factory`, `in_place_preparation_refuses_inputs_during_trace_capture`) and the doctests of both functions | the two entries move onto `EagerSession` methods and the target accessors fold into the execution context they describe |
| E15 | retained | `pub fn tenferro_ad::extension::record_eager_in_session(&mut tenferro_ad::EagerSession<'_>, alloc::sync::Arc<dyn tenferro_ops::ext_op::ExtensionOp>, &[&tenferro_ad::EagerTensor], alloc::vec::Vec<tenferro_tensor::types::Tensor>) -> tenferro_runtime::error::Result<alloc::vec::Vec<tenferro_ad::EagerTensor>>` | recording an extension op from outputs the caller already computed in its eager session | eager boundary \| extension authoring | `tenferro_ad::extension` | #3232: an op whose output extents depend on input values can build its payload only after its kernel ran, so the executing entries would run it twice; this entry records the op with the caller's outputs after validating inputs, engine ingress, pure and all-fresh declarations, output metadata against `infer_output_meta`, output placement and, when it records, the family's module registration. It executes nothing and is not a tensor operation of the grammar | scripts/check-api-registry-conformance.py; tenferro-ad `tests/integration/record_eager_extension.rs`, `src/extension/tests.rs` (`record_entry_follows_tracking_capture_and_no_grad`) and the function's doctest | the entry moves onto an `EagerSession` method with the other extension-authoring entries |
| E16 | retained | `pub const fn tenferro_ad::semantic_extension::SemanticLinearizeRequest<'a>::rule_set(self) -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet`<br>`pub const fn tenferro_ad::semantic_extension::SemanticLinearTransposeRequest<'a>::rule_set(&self) -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet`<br>`pub const fn tenferro_ad::semantic_extension::SemanticPrimalVjpRequest<'a>::rule_set(&self) -> &'a tenferro_ad::semantic_extension::SemanticExtensionRuleSet` | the active semantic extension rule set, exposed on the three extension AD rule requests | extension AD \| rule request accessor | `tenferro_ad::semantic_extension` | #3231 (F4 of #2691): a rule derives its pullback from its linearization by running `semantic_vjp`/`semantic_jvp` on a sub-program, which needs the rule set of the transform that dispatched it. The accessor reads a request field; it is not a tensor operation of the grammar | scripts/check-api-registry-conformance.py; tenferro-ad `tests/integration/semantic_rule_set_subprogram.rs` (VJP against a hand-written transpose and dot-product tests for f64 and c64, `grad(grad)` and `jvp(grad)`, `MissingRule` naming the inner family, inactive inputs), `src/semantic_extension/tests.rs` and the accessors' doctests | kept while extension AD rules receive request structs |
| E17 | retained | `pub fn tenferro_ad::semantic_extension::SemanticLinearTransposeRule::residual_mask_for_op(&self, &dyn tenferro_ops::ext_op::ExtensionOp) -> tenferro_ops::primitive_rules::ResidualSpec`<br>`pub fn tenferro_ad::semantic_extension::SemanticPrimalVjpRule::residual_mask_for_op(&self, &dyn tenferro_ops::ext_op::ExtensionOp) -> tenferro_ops::primitive_rules::ResidualSpec` | per-payload residual mask declaration on the two reverse-mode extension AD rule traits | extension AD \| rule trait declaration | `tenferro_ad::semantic_extension` | #3281: a multi-op extension family whose payloads need different residuals (such as `tenferro-special`'s I0e/I1e in `tenferro-sci-rs#3275`) overrides `residual_mask_for_op` instead of widening the family-wide `residual_mask()`; the default delegates to `residual_mask()`. It declares residual metadata on an AD rule trait, not a tensor operation of the grammar | scripts/check-api-registry-conformance.py; scripts/check-api-added-names.py; tenferro-ad `residual_audit` tests (`extension_residual_mask_can_depend_on_the_op_payload`, `extension_residual_mask_for_op_applies_to_linear_transpose_dispatch`) and both methods' doctests | kept while extension AD rule traits declare per-payload residual masks alongside family-wide residual_mask() |

<!-- api-ops:eager_ad:end -->
