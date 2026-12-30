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

The destination policy table records each operation's classification, view
route, destructive-aliasing decision and omission reason. View transforms and
non-concrete entries have no `_into` spelling; copy a view into distinct
storage with `TypedTensorView::to_col_major` (strided/offset),
`TypedTensorView::duplicate` (compact), `Engine::to_contiguous_read` or
`EagerSession::duplicate_value`. Destructive in-place execution exists only in
the external FFT exceptions E01/E23 (`_in_place`), never as `_into`; see
`docs/design/output-modes.md` for the route and aliasing boundary.

<!-- api-ops:linalg:begin -->
## linalg

| Op | concrete | traced | eager | Suffixes |
|---|---|---|---|---|
| `svd` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `svd`, `svd_with`, `svd_into` (overwrite) |
| `svdvals` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `svdvals`, `svdvals_with`, `svdvals_into` (overwrite) |
| `qr` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `qr`, `qr_with`, `qr_into` (overwrite) |
| `householder_qr` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `householder_qr` |
| `rank_revealing_qr` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `rank_revealing_qr`, `rank_revealing_qr_with`, `rank_revealing_qr_into` (overwrite) |
| `lu` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `lu`, `lu_into` (overwrite) |
| `full_piv_lu` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `full_piv_lu`, `full_piv_lu_into` (overwrite) |
| `full_piv_lu_truncated` | LinalgOps | — | — | `full_piv_lu_truncated`, `full_piv_lu_truncated_with`, `full_piv_lu_truncated_into` (overwrite) |
| `full_piv_lu_solve` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `full_piv_lu_solve`, `full_piv_lu_solve_into` (overwrite) |
| `solve` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `solve`, `solve_into` (overwrite) |
| `lstsq` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `lstsq`, `lstsq_into` (overwrite) |
| `triangular_solve` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `triangular_solve`, `triangular_solve_with`, `triangular_solve_into` (overwrite) |
| `cholesky` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `cholesky`, `cholesky_with`, `cholesky_into` (overwrite) |
| `eig` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eig`, `eig_into` (overwrite) |
| `eigvals` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eigvals`, `eigvals_into` (overwrite) |
| `eigh` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eigh`, `eigh_with`, `eigh_into` (overwrite) |
| `eigvalsh` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `eigvalsh`, `eigvalsh_with`, `eigvalsh_into` (overwrite) |
| `slogdet` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `slogdet`, `slogdet_into` (overwrite) |
| `det` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `det`, `det_into` (overwrite) |
| `inv` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `inv`, `inv_into` (overwrite) |
| `pinv` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `pinv`, `pinv_with`, `pinv_into` (overwrite) |
| `norm` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `norm`, `norm_with`, `norm_into` (overwrite) |
| `outer` | LinalgOps | TracedLinalgOps | EagerLinalgOps | `outer` |

### Destination policy

Current modes come from `into:`. Planned modes are targets not yet declared. Modes outside the target are intentionally out of scope. This matrix does not certify backend, device, layout, dtype, allocation, or destructive-aliasing behavior; aliasing is recorded per op in the `Aliasing` column.

Classification counts: `materializing` 22, `view_transform` 0, `non_concrete` 0, `opaque_state` 1.

| Op | Class | View route | Aliasing | Current | Target | Planned | Rationale |
|---|---|---|---|---|---|---|---|
| `svd` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `svdvals` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `qr` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `householder_qr` | opaque_state | — | forbidden | — | — | — | Opaque Householder state is not a writable destination (#3366). |
| `rank_revealing_qr` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `lu` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `full_piv_lu` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `full_piv_lu_truncated` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `full_piv_lu_solve` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `solve` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `lstsq` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `triangular_solve` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `cholesky` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `eig` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `eigvals` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `eigh` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `eigvalsh` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `slogdet` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `det` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `inv` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `pinv` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `norm` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `outer` | materializing | — | forbidden | — | overwrite, accumulate, scaled | overwrite, accumulate, scaled | Overwrite, accumulate and scaled destinations not yet implemented; remaining scope is the concrete `outer_into` composed from `dot_general_into`, tracked in #3349. |

### svd

Singular value decomposition `a = u diag(s) vh`; `SvdShape::Full` returns the full-matrices factors. `svd_into` overwrites one destination per output.

- Options: `SvdOptions`
- Output: `Svd<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `u` and `vh` have the dtype of `a`; `s` is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `svd_into` writes straight into the destinations when all are compact column-major tensors of the output shapes and the options are the defaults (thin); otherwise it computes the decomposition and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves every destination untouched; after a provider failure the contents of the destinations are unspecified.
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
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `svdvals_into` writes straight into `dest` when it is a compact column-major tensor of the shape of the result; otherwise it computes the singular values and copies them in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - `driver` is a hint for providers that can choose a driver; the current CPU provider ignores it
  - `svdvals_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### qr

Thin QR factorization `a = q r`. `qr_into` overwrites one destination per output.

- Options: `QrOptions`
- Output: `Qr<V>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `q` and `r` have the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `qr_into` writes straight into the destinations when both are compact column-major tensors of the output shapes (for both `QrGauge::Raw` and `QrGauge::PositiveDiagonal`); otherwise it computes the factorization and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves every destination untouched; after a provider failure the contents of the destinations are unspecified.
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
  - `householder_qr_into` is intentionally omitted: `HouseholderQr` is opaque factorization state whose private buffers are not exposed as writable destinations

### rank_revealing_qr

Column-pivoted QR with a numerical rank: `q`, `r`, `column_permutation` and `rank`. `rank_revealing_qr_into` overwrites one destination per output.

- Options: `RankRevealingQrOptions`
- Output: `RankRevealingQrResult<V, I>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `q` and `r` have the dtype of `a`; `column_permutation` and `rank` are i64.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `rank_revealing_qr_into` preflights all four destinations before any write; on CPU it writes straight into compact column-major destinations when `options.gauge == QrGauge::Raw` and the operand is non-empty with non-negative strides, and otherwise (non-compact destinations, a non-raw gauge, negative-stride or empty operands, or CUDA) computes the factorization and copies all four outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `rank_revealing_qr_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### lu

Partial-pivot LU `a = p l u`; `p` is a permutation matrix and `parity` is the real sign of the permutation. `lu_into` overwrites one destination per output.

- Options: none
- Output: `Lu<V>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `parity` (+1 or -1) have the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `lu_into` preflights all four destinations before any write; on CPU it writes straight into compact column-major destinations for non-empty operands with non-negative strides, and otherwise (non-compact destinations, negative-stride or empty operands, or CUDA) computes the factorization and copies all four outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `lu_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### full_piv_lu

Complete-pivot LU `p a qᵀ = l u` (`a = pᵀ l u q`) of an `m x n` matrix, square or rectangular: with `k = min(m, n)`, `p` is the `m x m` and `q` the `n x n` permutation matrix, `l` the unit-lower `m x k` and `u` the upper `k x n` factor, and `parity` the real sign of the permutations. `full_piv_lu_into` overwrites one destination per output.

- Options: none
- Output: `FullPivLu<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `q` have the dtype of `a`; `parity` (+1 or -1) is real for every input dtype and both routes.
- Layout: A rank-2 matrix with non-negative strides is read in place; a negative stride or a batched input (rank >= 3) is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred. `full_piv_lu_into` preflights all five destinations before any write; on CPU it writes `p`, `l`, `u` and `q` straight into compact column-major destinations for non-empty operands with non-negative strides (converting the scalar parity through a pooled batch-sized buffer), and otherwise (non-compact destinations, negative-stride or empty operands) computes the factorization and copies all five outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `full_piv_lu_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### full_piv_lu_truncated

Rank-truncated complete-pivot LU `p a qᵀ ≈ l u`: the factorization stops at `max_rank` pivots or at the first pivot that fails the absolute/relative tolerance, and reports the accepted `rank`. With default options it is `full_piv_lu` plus `rank = min(m, n)`. `full_piv_lu_truncated_into` overwrites one destination per output.

- Options: `FullPivLuTruncation`
- Output: `FullPivLuTruncated<V, R, I>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `q` have the dtype of `a`; `parity` (+1 or -1) is real for every input; `rank` is i64. `l` is `m x c` and `u` is `c x n` with the capacity `c = min(m, n, max_rank)`; columns of `l` and rows of `u` past an item's rank are zero.
- Layout: A rank-2 matrix with non-negative strides is read in place; a negative stride or a batched input (rank >= 3) is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred. `full_piv_lu_truncated_into` preflights all six destinations against the declared capacity `c = min(m, n, max_rank)` before any write; on CPU it writes `p`, `l`, `u` and `q` (including the zero-filled unused factor tails past `rank`) straight into compact column-major destinations for non-empty operands with `c > 0` and non-negative strides, and otherwise (non-compact destinations, `c == 0`, negative-stride or empty operands) computes the factorization and copies all six outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager layers: not available (no derivative is defined for a data-dependent rank)
  - CUDA: returns `Unsupported`, as `full_piv_lu` does
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `full_piv_lu_truncated_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### full_piv_lu_solve

Solves `a x = b` through the complete-pivot LU of `a`; a rank-deficient system is rejected. `full_piv_lu_solve_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: `a` and `b` that are not owned compact tensors (views, typed tensors) are first made compact (same placement and dtype); owned tensors are read in place. Operands stay on their device; nothing is transferred. `full_piv_lu_solve_into` reads a strided operand with non-negative strides in place and writes a single solution straight into `dest` when `dest` is a compact column-major host tensor of the shape of `b`. For a batch with multiple systems, it stages the solutions in pooled scratch and copies them only after every system succeeds. A strided `dest`, a negative-stride or empty operand, a vector right-hand side whose matrix descriptor does not fit inline, or a provider without a destination path uses the allocating solve and a same-device copy. `a` and `b` are never modified. A rejected call or a singular system anywhere in the batch leaves `dest` untouched. CUDA has no complete-pivot solve, so there is no fallback: `full_piv_lu_solve` and `full_piv_lu_solve_into` both return `Unsupported` there, and `dest` is untouched.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `full_piv_lu_solve_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### solve

Solves `a x = b` with a partial-pivot LU of `a`; `solve_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: A non-empty rank-2 `a` with a non-empty rank-1 or rank-2 `b` is read in place (`b` is gathered straight into the right-hand side); any other shape or layout is gathered once into compact buffers of the same placement and dtype. `solve_into` writes the solution into `dest` directly when `dest` is a column-major matrix of the shape of `b` (a padded leading dimension is allowed); otherwise it computes the solution and copies it in. Operands and `dest` must be on the same device; nothing is transferred. `a` and `b` are never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - `solve_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`

### lstsq

Least-squares solution of `a x = b` for a tall or square, full-column-rank `a` (thin QR, then a triangular solve). `lstsq_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: `a` is read like `qr` reads it (rank-2 with non-negative strides in place, otherwise gathered once into a compact buffer of the same placement and dtype); `b` is read in place by the contraction. Operands stay on their device; nothing is transferred. `lstsq_into` runs the same QR and contraction into same-device intermediates; the closing triangular solve writes straight into `dest` when `dest` is a compact column-major host tensor of the shape of `x`, and otherwise (a strided `dest`, an empty system, a provider without a direct write) solves in a same-device temporary and copies it in; CUDA always takes this copy. `dest` must be on the engine's device, which is checked before the QR. `a` and `b` are never modified. A rejected call leaves `dest` untouched; after a provider failure in the triangular solve its contents are unspecified.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - an underdetermined (wide, `rows < cols`) system returns a `Validation` error
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `lstsq_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### triangular_solve

Solves a triangular system with `a` (or its transpose) on the chosen side; only the selected triangle of `a` is read. `triangular_solve_into` overwrites a destination.

- Options: `TriangularSolveOptions`
- Output: `V`
- Dtypes: `a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.
- Layout: A rank-2 `a` with non-negative strides is read in place and a rank-2 `b` is gathered straight into the right-hand side; any other shape or layout is gathered once into compact buffers of the same placement and dtype. Operands stay on their device; nothing is transferred. `triangular_solve_into` writes the solution straight into `dest` when `dest` is a compact column-major tensor of the shape of `b`; otherwise, and for the adjoint of a complex `a`, it computes the solution and copies it in. `a` and `b` are never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `triangular_solve_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### cholesky

Cholesky factor of a Hermitian positive-definite matrix: `l` (lower) or `u = l^H` (upper). `cholesky_into` overwrites a destination.

- Options: `CholeskyOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `l` has the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `cholesky_into` writes the lower factor straight into `dest` when `dest` is a compact column-major tensor of the shape of `a` (batched inputs included); otherwise, and for the upper factor, it computes the factor and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `cholesky_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### eig

General eigendecomposition `a v = v diag(values)`; eigenvectors have unit 2-norm. `eig_into` overwrites one destination per output.

- Options: none
- Output: `Eig<C>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `values` and `vectors` are complex (Complex32 for f32 and Complex32 input, Complex64 otherwise).
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3) on the `eig` route, is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `eig_into` validates both destinations (shape, dtype, placement, writability, engine residency and non-overlap) before any write; on CPU its direct path handles compact column-major host destinations for non-empty inputs with non-negative strides, reading a batched input in place and computing the decomposition and eigenvector normalization in pooled scratch before copying both outputs into the destinations, and only its fallback path gathers a batched input into a compact buffer, computes the decomposition on the same device, and copies each output in. A failing decomposition or normalization leaves the destinations unchanged.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`, `NumericalFailure(NonFinite)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `eig_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### eigvals

Eigenvalues of a general matrix, as complex numbers. `eigvals_into` overwrites a destination.

- Options: none
- Output: `C`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is complex.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3) on the `eigvals` route, is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigvals_into` validates `dest` (shape, dtype, placement, writability, engine residency and non-overlap) before any write; on CPU its direct path writes straight into a compact column-major host destination for non-empty single-matrix inputs with non-negative strides, reads a batched input in place and computes its eigenvalues into pooled scratch before copying them in, and only its fallback path gathers a batched input into a compact buffer, computes the eigenvalues on the same device, and copies them in. A failing decomposition leaves the destination unchanged.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`, `NumericalFailure(NonFinite)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): `eigvals_into` is not available; returns `Unsupported`
  - `eigvals_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### eigh

Eigendecomposition of a Hermitian matrix (the triangle named by `EighOptions::uplo` is read, lower by default); `values` are real and ascending. `eigh_into` overwrites one destination per output.

- Options: `EighOptions`
- Output: `Eigh<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `vectors` has the dtype of `a`; `values` is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigh_into` writes straight into the destinations when both are compact column-major tensors of the output shapes and the options are the defaults; otherwise it computes the decomposition and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves every destination untouched; after a provider failure the contents of the destinations are unspecified.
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
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigvalsh_into` writes straight into `dest` when it is a compact column-major tensor of the shape of the result; otherwise it computes the eigenvalues and copies them in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - `driver` is a hint for providers that can choose a driver; the current CPU provider ignores it
  - `eigvalsh_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### slogdet

Sign and natural log of the absolute determinant of a square matrix. `slogdet_into` overwrites one destination per output.

- Options: none
- Output: `Slogdet<V, R>`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. `sign` has the dtype of `a`; `log_abs_det` is real.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `slogdet_into` validates both destinations (scalar or batched shape, dtype, placement, writability, engine residency and non-overlap) before any write, computes the result on the same device through the `slogdet` route, and copies `sign` and `log_abs_det` into their destinations.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `slogdet_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched

### det

Determinant of a square matrix, computed as `sign * exp(log_abs_det)`. `det_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `det_into` validates `dest` (scalar or batched shape, dtype, placement, writability, engine residency and non-overlap) before any write, computes the determinant on the same device through the `det` route, and copies it into `dest`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `det_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### inv

Inverse of a square matrix (a solve against the identity). `inv_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.
- Layout: A rank-2 `a` is read in place by the solve (the identity right-hand side is allocated compact); any other shape or layout is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred. `inv_into` allocates the identity and solves straight into `dest` when `a` is a non-empty rank-2 matrix and `dest` is a column-major host matrix (a leading dimension is allowed); a batched `a`, any other `dest` layout or a provider without a direct write computes the inverse in a same-device temporary and copies it in; CUDA always takes this copy. `dest` must be on the engine's device, which is checked before the solve. `a` is never modified. A rejected call leaves `dest` untouched. On the CPU a singular `a` is a `NumericalFailure` and also leaves `dest` untouched; the CUDA solve does not check singularity, so a singular `a` there reports no error and `dest` receives non-finite or meaningless values.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(Singular)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `inv_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### pinv

Moore-Penrose pseudoinverse through the SVD; singular values below `rtol * max(s)` are dropped. `pinv_into` overwrites a destination.

- Options: `PinvOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.
- Layout: A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the SVD. Operands stay on their device; nothing is transferred. `pinv_into` runs the same SVD and scaling into same-device intermediates; the closing contraction overwrites `dest` through the engine's destination-aware `dot_general`, which on the CPU writes compact and strided destinations directly. On a CUDA session the contraction computes its result in a same-device temporary and copies it into `dest` only after the contraction succeeds, so an error leaves `dest` untouched; a CUDA destination view wider than the dot copy ABI's rank limit, or a destination the CUDA engine does not own, is refused before the SVD. `dest` must be on the engine's device, which is checked before the SVD. `a` is never modified. A rejected call or a non-converged SVD leaves `dest` untouched.
- Errors: `Validation`, `Unsupported`, `NumericalFailure(NonConvergence)`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `pinv_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### norm

Vector or matrix norm over the chosen axes, selected by `NormOrd`; `NormOrd::Zero` counts entries `!= 0` (NaN counts as nonzero). `norm_into` overwrites a destination.

- Options: `NormOptions`
- Output: `R`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is real.
- Layout: `NormOrd::Frobenius` over all axes of a strided operand is one fused pass that reads it in place; the other orders read the operand through strided reductions, and a matrix norm over axes that are not the leading two first moves them to the front (a layout change of the same placement and dtype). Operands stay on their device; nothing is transferred. `norm_into` validates options and `dest` (scalar or reduced shape, real magnitude dtype, placement, writability, engine residency and non-overlap) before any write, computes the norm on the same device through the `norm` route, and copies it into `dest`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`
  - `norm_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### outer

Outer product of two rank-1 tensors: `out[i, j] = a[i] * b[j]` (neither operand is conjugated).

- Options: none
- Output: `V`
- Dtypes: Same dtype rules as `dot_general` on the same surface (concrete requires matching dtypes; traced and eager follow `dot_general`). Typed inputs require `LinalgScalar` (f32, f64, Complex32, Complex64).
- Layout: Composed from `dot_general` with no contracting and no batch dimensions; operands stay on their device and are read through `TensorRead`. Symbolic extents of both rank-1 operands are carried into the traced `[m, n]` result.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - rank-1 operands only; batched products use `dot_general` directly

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E08 | retired | `tenferro_linalg::svd_with_exec`<br>`tenferro_linalg::svd_values_with_exec`<br>`tenferro_linalg::qr_with_exec`<br>`tenferro_linalg::eigh_with_exec`<br>`tenferro_linalg::eigh_values_with_exec`<br>`tenferro_linalg::eig_values_with_exec` | free functions that run a factorization on a borrowed execution bundle and buffer pool | legacy \| free function | `tenferro_linalg::with_exec` | retired: replaced by CpuEngine::with_lanes, which hands each lane an engine that runs the ordinary grammar (view.svd_with(&opts, lane)); the six entries were added for #2462 to split threads into lanes | retired: the P7 prototype verified lifetime, buffer reuse, nesting and concurrency, and no retention after the call; the lane route keeps the steady-state allocation counts of the former entries | met: the six functions, their module and the Borrowed-Exec section of the crate docs were removed (#2552 S3); lanes and the grammar replace them |

<!-- api-ops:linalg:end -->

<!-- api-ops:core:begin -->
## core

| Op | concrete | traced | eager | Suffixes |
|---|---|---|---|---|
| `exp` | CoreOps | described | described | `exp`, `exp_into` (overwrite) |
| `neg` | CoreOps | described | described | `neg`, `neg_into` (overwrite) |
| `sign` | CoreOps | described | described | `sign`, `sign_into` (overwrite) |
| `conj` | CoreOps | described | described | `conj`, `conj_into` (overwrite) |
| `log` | CoreOps | described | described | `log`, `log_into` (overwrite) |
| `expm1` | CoreOps | described | described | `expm1`, `expm1_into` (overwrite) |
| `log1p` | CoreOps | described | described | `log1p`, `log1p_into` (overwrite) |
| `erf` | CoreOps | described | described | `erf`, `erf_into` (overwrite) |
| `erfc` | CoreOps | described | described | `erfc`, `erfc_into` (overwrite) |
| `sin` | CoreOps | described | described | `sin`, `sin_into` (overwrite) |
| `cos` | CoreOps | described | described | `cos`, `cos_into` (overwrite) |
| `tanh` | CoreOps | described | described | `tanh`, `tanh_into` (overwrite) |
| `sqrt` | CoreOps | described | described | `sqrt`, `sqrt_into` (overwrite) |
| `rsqrt` | CoreOps | described | described | `rsqrt`, `rsqrt_into` (overwrite) |
| `abs` | CoreOps | described | described | `abs`, `abs_into` (overwrite) |
| `sigmoid` | CoreOps | described | described | `sigmoid`, `sigmoid_into` (overwrite) |
| `silu` | CoreOps | described | described | `silu`, `silu_into` (overwrite) |
| `softplus` | CoreOps | described | described | `softplus`, `softplus_into` (overwrite) |
| `gelu` | CoreOps | described | described | `gelu`, `gelu_into` (overwrite) |
| `gelu_tanh` | CoreOps | described | described | `gelu_tanh`, `gelu_tanh_into` (overwrite) |
| `mul` | CoreOps | described | described | `mul`, `mul_into` (overwrite) |
| `sub` | CoreOps | described | described | `sub`, `sub_into` (overwrite) |
| `div` | CoreOps | described | described | `div`, `div_into` (overwrite) |
| `rem` | CoreOps | described | described | `rem`, `rem_into` (overwrite) |
| `pow` | CoreOps | described | described | `pow`, `pow_into` (overwrite) |
| `xlogy` | CoreOps | described | described | `xlogy`, `xlogy_into` (overwrite) |
| `maximum` | CoreOps | described | described | `maximum`, `maximum_into` (overwrite) |
| `minimum` | CoreOps | described | described | `minimum`, `minimum_into` (overwrite) |
| `add` | CoreOps | described | described | `add`, `add_into` (overwrite) |
| `matmul` | CoreOps | described | described | `matmul`, `matmul_into` (overwrite, accumulate, scaled) |
| `compare` | CoreOps | described | described | `compare`, `compare_into` (overwrite) |
| `clamp` | CoreOps | described | described | `clamp`, `clamp_into` (overwrite) |
| `where_select` | CoreOps | described | described | `where_select`, `where_select_into` (overwrite) |
| `dot_general` | CoreOps | described | described | `dot_general`, `dot_general_with`, `dot_general_into` (overwrite, accumulate, scaled) |
| `reduce_sum` | CoreOps | described | described | `reduce_sum`, `reduce_sum_into` (overwrite) |
| `reduce_max` | CoreOps | described | described | `reduce_max`, `reduce_max_into` (overwrite) |
| `reduce_min` | CoreOps | described | described | `reduce_min`, `reduce_min_into` (overwrite) |
| `reduce_prod` | CoreOps | described | described | `reduce_prod`, `reduce_prod_into` (overwrite) |
| `reduce_sum_squares` | CoreOps | described | described | `reduce_sum_squares`, `reduce_sum_squares_into` (overwrite) |
| `reduce_mean` | CoreOps | described | described | `reduce_mean`, `reduce_mean_into` (overwrite) |
| `reshape` | CoreOps | described | described | `reshape` |
| `broadcast_in_dim` | CoreOps | described | described | `broadcast_in_dim` |
| `transpose` | CoreOps | described | described | `transpose` |
| `reverse` | CoreOps | described | described | `reverse` |
| `tril` | CoreOps | described | described | `tril`, `tril_into` (overwrite) |
| `triu` | CoreOps | described | described | `triu`, `triu_into` (overwrite) |
| `extract_diag` | CoreOps | described | described | `extract_diag`, `extract_diag_into` (overwrite) |
| `embed_diag` | CoreOps | described | described | `embed_diag`, `embed_diag_into` (overwrite) |
| `slice` | CoreOps | described | described | `slice` |
| `pad` | CoreOps | described | described | `pad`, `pad_into` (overwrite) |
| `gather` | CoreOps | described | described | `gather`, `gather_into` (overwrite) |
| `scatter` | CoreOps | described | described | `scatter`, `scatter_into` (overwrite) |
| `dynamic_slice` | CoreOps | described | described | `dynamic_slice`, `dynamic_slice_into` (overwrite) |
| `dynamic_update_slice` | CoreOps | — | — | `dynamic_update_slice`, `dynamic_update_slice_into` (overwrite) |
| `concatenate` | CoreOps | described | described | `concatenate`, `concatenate_into` (overwrite) |
| `convert` | CoreOps | described | described | `convert`, `convert_into` (overwrite) |
| `cast` | CoreOps | described | described | `cast`, `cast_into` (overwrite) |
| `scale_real` | CoreOps | described | described | `scale_real`, `scale_real_into` (overwrite) |
| `scale_complex` | CoreOps | described | described | `scale_complex`, `scale_complex_into` (overwrite) |
| `softmax` | CoreOps | described | described | `softmax`, `softmax_into` (overwrite) |
| `log_softmax` | CoreOps | described | described | `log_softmax`, `log_softmax_into` (overwrite) |
| `masked_softmax` | CoreOps | described | described | `masked_softmax`, `masked_softmax_into` (overwrite) |
| `masked_log_softmax` | CoreOps | described | described | `masked_log_softmax`, `masked_log_softmax_into` (overwrite) |
| `take_along_axis` | CoreOps | described | described | `take_along_axis`, `take_along_axis_into` (overwrite) |
| `layer_norm` | CoreOps | described | described | `layer_norm`, `layer_norm_into` (overwrite) |
| `rms_norm` | CoreOps | described | described | `rms_norm`, `rms_norm_into` (overwrite) |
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
| `reduce_sum_keepdims` | CoreOps | described | described | `reduce_sum_keepdims`, `reduce_sum_keepdims_into` (overwrite) |
| `reduce_mean_keepdims` | CoreOps | described | described | `reduce_mean_keepdims`, `reduce_mean_keepdims_into` (overwrite) |
| `reduce_max_keepdims` | CoreOps | described | described | `reduce_max_keepdims`, `reduce_max_keepdims_into` (overwrite) |
| `reduce_min_keepdims` | CoreOps | described | described | `reduce_min_keepdims`, `reduce_min_keepdims_into` (overwrite) |
| `reduce_prod_keepdims` | CoreOps | described | described | `reduce_prod_keepdims`, `reduce_prod_keepdims_into` (overwrite) |
| `expand_dims` | CoreOps | described | described | `expand_dims` |
| `squeeze` | CoreOps | described | described | `squeeze` |
| `moveaxis` | CoreOps | described | described | `moveaxis` |
| `zeros_like` | CoreOps | described | described | `zeros_like` |
| `ones_like` | CoreOps | described | described | `ones_like` |

### Destination policy

Current modes come from `into:`. Planned modes are targets not yet declared. Modes outside the target are intentionally out of scope. This matrix does not certify backend, device, layout, dtype, allocation, or destructive-aliasing behavior; aliasing is recorded per op in the `Aliasing` column.

Classification counts: `materializing` 68, `view_transform` 8, `non_concrete` 10, `opaque_state` 0.

| Op | Class | View route | Aliasing | Current | Target | Planned | Rationale |
|---|---|---|---|---|---|---|---|
| `exp` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `neg` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `sign` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `conj` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `log` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `expm1` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `log1p` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `erf` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `erfc` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `sin` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `cos` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `tanh` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `sqrt` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `rsqrt` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `abs` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `sigmoid` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `silu` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `softplus` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `gelu` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `gelu_tanh` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `mul` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `sub` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `div` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `rem` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `pow` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `xlogy` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `maximum` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `minimum` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `add` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `matmul` | materializing | — | forbidden | overwrite, accumulate, scaled | overwrite, accumulate, scaled | — | — |
| `compare` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `clamp` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `where_select` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `dot_general` | materializing | — | forbidden | overwrite, accumulate, scaled | overwrite, accumulate, scaled | — | — |
| `reduce_sum` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_max` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_min` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_prod` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_sum_squares` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_mean` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reshape` | view_transform | conditional_view | forbidden | — | — | — | Conditional view transform: no destination spelling; concrete returns an owned copy, eager shares a retained view when the layout can express it and otherwise materializes, and traced `Reshape` folds/reuses a compact source only conditionally (#3359). |
| `broadcast_in_dim` | view_transform | metadata_view | forbidden | — | — | — | View transform: no destination spelling; concrete returns an owned copy, eager shares a stride-0 retained view, and traced `BroadcastInDim` folds as a metadata input view or reads a borrowed input as a view and otherwise materializes (#3359). |
| `transpose` | view_transform | metadata_view | forbidden | — | — | — | View transform: no destination spelling; concrete returns an owned copy, eager shares a retained view, and traced `Transpose` folds as a metadata input view or reads a borrowed input as a view and otherwise materializes (#3359). |
| `reverse` | view_transform | materializing | forbidden | — | — | — | Materializing transform: no destination spelling; concrete, eager and traced `Reverse` materialize an owned result because reverse has no metadata view form (#3359). |
| `tril` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `triu` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `extract_diag` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `embed_diag` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `slice` | view_transform | metadata_view | forbidden | — | — | — | View transform: no destination spelling; concrete returns an owned copy, eager shares a retained view, and traced `Slice` folds as a metadata input view or reads a borrowed input as a view and otherwise materializes (#3359). |
| `pad` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `gather` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `scatter` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `dynamic_slice` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `dynamic_update_slice` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `concatenate` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `convert` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `cast` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `scale_real` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `scale_complex` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `softmax` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `log_softmax` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `masked_softmax` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `masked_log_softmax` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `take_along_axis` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `layer_norm` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `rms_norm` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `select` | non_concrete | — | forbidden | — | — | — | No concrete receiver: traced/eager alias of `where_select`; the concrete form is intentionally omitted (#3359). |
| `stack` | non_concrete | — | forbidden | — | — | — | No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `reshape` and `concatenate` (#3359). |
| `index_select` | non_concrete | — | forbidden | — | — | — | No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `gather` (#3359). |
| `slice_axis` | non_concrete | — | forbidden | — | — | — | No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `slice` (#3359). |
| `take_axis` | non_concrete | — | forbidden | — | — | — | No concrete receiver: traced/eager only; the concrete form is intentionally omitted in favor of `gather` (#3359). |
| `take_rows` | non_concrete | — | forbidden | — | — | — | No concrete receiver: eager-only helper; concrete and traced forms are intentionally omitted (#3359). |
| `take_cols` | non_concrete | — | forbidden | — | — | — | No concrete receiver: eager-only helper; concrete and traced forms are intentionally omitted (#3359). |
| `take_block` | non_concrete | — | forbidden | — | — | — | No concrete receiver: eager-only helper; concrete and traced forms are intentionally omitted (#3359). |
| `dynamic_truncate` | non_concrete | — | forbidden | — | — | — | No concrete receiver: traced-only graph op; concrete and eager forms are intentionally omitted (#3359). |
| `pad_to_match` | non_concrete | — | forbidden | — | — | — | No concrete receiver: traced-only graph op; concrete and eager forms are intentionally omitted (#3359). |
| `reduce_sum_keepdims` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_mean_keepdims` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_max_keepdims` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_min_keepdims` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `reduce_prod_keepdims` | materializing | — | forbidden | overwrite | overwrite | — | — |
| `expand_dims` | view_transform | conditional_view | forbidden | — | — | — | Conditional view transform: no destination spelling; composed from `reshape`, so concrete copies, eager shares a retained view only when the layout is expressible, and traced follows the conditional reshape route (#3359). |
| `squeeze` | view_transform | conditional_view | forbidden | — | — | — | Conditional view transform: no destination spelling; composed from `reshape`, so concrete copies, eager shares a retained view only when the layout is expressible, and traced follows the conditional reshape route (#3359). |
| `moveaxis` | view_transform | metadata_view | forbidden | — | — | — | View transform: no destination spelling; composed from `transpose`, so concrete copies, eager shares a retained view, and traced follows the metadata transpose view route and otherwise materializes (#3359). |
| `zeros_like` | materializing | — | forbidden | — | overwrite | overwrite | Overwrite destination not yet implemented; remaining scope is the concrete `zeros_like_into` with the shared destination validation, tracked in #3349. |
| `ones_like` | materializing | — | forbidden | — | overwrite | overwrite | Overwrite destination not yet implemented; remaining scope is the concrete `ones_like_into` with the shared destination validation, tracked in #3349. |

### exp

Elementwise exponential.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `exp_into` validates the overwrite destination before any provider work, runs the allocating `exp` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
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
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sign_into` validates the overwrite destination before any provider work, runs the allocating `sign` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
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
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `log_into` validates the overwrite destination before any provider work, runs the allocating `log` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### expm1

Elementwise `exp(x) - 1`.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `expm1_into` validates the overwrite destination before any provider work, runs the allocating `expm1` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### log1p

Elementwise `log(1 + x)`.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `log1p_into` validates the overwrite destination before any provider work, runs the allocating `log1p` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### erf

Elementwise error function.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `erf_into` validates the overwrite destination before any provider work, runs the allocating `erf` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### erfc

Elementwise complementary error function.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::erfc(&self) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: f32 or f64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `erfc_into` validates the overwrite destination before any provider work, runs the allocating `erfc` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### sin

Elementwise sine.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sin_into` validates the overwrite destination before any provider work, runs the allocating `sin` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### cos

Elementwise cosine.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `cos_into` validates the overwrite destination before any provider work, runs the allocating `cos` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### tanh

Elementwise hyperbolic tangent.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `tanh_into` validates the overwrite destination before any provider work, runs the allocating `tanh` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### sqrt

Elementwise square root.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `sqrt_into` validates the overwrite destination before any provider work, runs the allocating `sqrt` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### rsqrt

Elementwise reciprocal square root.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `rsqrt_into` validates the overwrite destination before any provider work, runs the allocating `rsqrt` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### abs

Elementwise absolute value; complex inputs return their modulus.

- Options: none
- Output: `R`
- Dtypes: Any numeric dtype; complex inputs return the real dtype of the same precision.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `abs_into` validates the overwrite destination shape, placement, overlap and the real result dtype (complex inputs produce their real component type) before any provider work, runs the allocating `abs` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from the result is rejected before writing. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### sigmoid

Logistic sigmoid.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `sigmoid_into` validates the overwrite destination before any provider work, runs the allocating `sigmoid` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### silu

SiLU (`x * sigmoid(x)`).

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `silu_into` validates the overwrite destination before any provider work, runs the allocating `silu` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### softplus

Softplus `log(1 + exp(x))`.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `softplus_into` validates the overwrite destination before any provider work, runs the allocating `softplus` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### gelu

GELU with the exact error function.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `gelu_into` validates the overwrite destination before any provider work, runs the allocating `gelu` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### gelu_tanh

GELU with the tanh approximation.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: One core semantic op: executes on the engine through `TensorAnalytic::activation_read`, which reads the operand through `TensorRead` and returns one engine-allocated output. `gelu_tanh_into` validates the overwrite destination before any provider work, runs the allocating `gelu_tanh` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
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
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `rem_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `rem` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### pow

Elementwise power with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `pow_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `pow` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### xlogy

Elementwise x * log(y) with xlogy(0, y) = 0 for non-NaN y, with broadcasting.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::xlogy(&self, &tenferro_runtime::traced::TracedTensor) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: Both operands share a real float dtype (f32 or f64); the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `xlogy_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `xlogy` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### maximum

Elementwise maximum with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `maximum_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `maximum` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### minimum

Elementwise minimum with broadcasting.

- Options: none
- Output: `V`
- Dtypes: Both operands share a numeric dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `minimum_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `minimum` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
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

Matrix product of two rank-2 operands; use `dot_general` for batched products.

- Options: none
- Output: `V`
- Dtypes: Both operands share a floating-point or complex dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `matmul_into` validates the rank-2 shape helper (`matmul_config_for_shapes`), shared operand/destination dtype, `Dest` scalar dtypes, and non-overlapping destination storage, then dispatches through `Engine::dot_general_read_into_accum` with `Dest::Overwrite`, `Dest::Accumulate`, or `Dest::Scaled` semantics (`Overwrite` and `beta == 0` never read previous destination values; validation and unsupported errors occur before writes). On CUDA an owned destination is written directly by cuTENSOR; a strided or offset destination view computes in a same-device compact scratch and is copied once, and host, foreign, read-only, over-rank or unsupported-dtype destinations are refused before staging or writing.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `matmul`; `matmul_into` exists on the concrete layer only

### compare

Elementwise comparison with broadcasting; returns a `bool` tensor.

- Options: none
- Output: `B`
- Dtypes: Both operands share a dtype; the result is `bool`.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `compare_into` validates the overwrite destination shape, placement, overlap and the `Bool` result dtype before any provider work, runs the allocating `compare` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from the `Bool` result is rejected before writing. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### clamp

Elementwise clamp to `[lower, upper]` with broadcasting.

- Options: none
- Output: `V`
- Dtypes: All operands share a real dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `clamp_into` validates the overwrite destination against the broadcast result shape before any provider work, runs the allocating `clamp` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### where_select

Elementwise selection: `on_true` where the receiver is true, `on_false` elsewhere, with broadcasting. The receiver is the `bool` condition; a typed receiver must be `TypedTensor<bool>`.

- Options: none
- Output: `<Y::Repr as tenferro_tensor::Repr>::Value`
- Dtypes: Receiver `bool`; the branches share a dtype, which is the result dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `where_select_into` validates the overwrite destination shape, placement, overlap and the selected branch dtype before any provider work, runs the allocating `where_select` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from the selected branch result is rejected before writing. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### dot_general

General contraction with batch dimensions (`DotGeneralConfig`); `DotGeneralOptions` conjugates an operand.

- Options: `tenferro_tensor::DotGeneralOptions`
- Output: `V`
- Dtypes: Both operands share a floating-point or complex dtype; the result has that dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `dot_general_into` validates shared operand/destination dtype, `Dest` scalar dtypes, and non-overlapping destination storage, maps `DotGeneralOptions` conjugation and `Dest` through `Dest::into_accumulation`, and dispatches through `Engine::dot_general_read_into_accum` (`Overwrite` and `beta == 0` never read previous destination values; validation and unsupported errors occur before writes). On CUDA an owned destination is written directly by cuTENSOR; a strided or offset destination view computes in a same-device compact scratch and is copied once, and host, foreign, read-only, over-rank or unsupported-dtype destinations are refused before staging or writing.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced: no `dot_general_with`; conjugate an operand with `conj()` first
  - traced and eager: no `dot_general_into`; `dot_general_into` exists on the concrete layer only

### reduce_sum

Sum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_sum_into` normalizes the signed axes with the same rules as `reduce_sum`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_max

Maximum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_max_into` normalizes the signed axes with the same rules as `reduce_max`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_min

Minimum over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_min_into` normalizes the signed axes with the same rules as `reduce_min`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_prod

Product over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_prod_into` normalizes the signed axes with the same rules as `reduce_prod`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_sum_squares

Sum of squared magnitudes over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `reduce_sum_squares_into` normalizes the signed axes with the same rules as `reduce_sum_squares`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_mean

Mean over `axes` (`None`: every axis); axes are signed, `-1` is the last axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `reduce_mean_into` normalizes the signed axes with the same rules as `reduce_mean`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reshape

Reshape to `shape` in column-major element order.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Concrete execution calls `Engine::reshape_read` and returns an owned compact result (a copy). Eager execution shares the retained container as a view when its layout can express the new shape and otherwise materializes through the engine. Traced execution records `Reshape`: the compiler folds it as an input view only from a compact engine result with no pending view, reads a standalone borrowed input as a view when the view form applies, relabels a last-use owned compact tensor in place, and otherwise materializes; a noncompact strided source materializes.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### broadcast_in_dim

Broadcast to `shape`; `dims[i]` is the output axis of input axis `i` (an IR-level dimension map, unsigned like the `*Config` structs).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Concrete execution calls `Engine::broadcast_in_dim_read` and materializes an owned compact result (zero-stride reads, copied on output). Eager execution shares the retained container as a stride-0 view without copying. Traced execution records `BroadcastInDim`: the compiler folds it as a zero-stride metadata input view when its single consumer reads through a view, reads a standalone borrowed input as a view via `view_backend_op`, and otherwise materializes.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### transpose

Permute axes; `perm` is signed (`-1` is the last axis).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Concrete execution calls `Engine::transpose_read` and returns an owned compact result. Eager execution shares the retained container as a view without copying. Traced execution records `Transpose`: the compiler folds it as a metadata input view when its single consumer reads through a view, reads a standalone borrowed input as a view via `view_backend_op`, and otherwise materializes.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reverse

Reverse the order of elements along `axes` (signed).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Concrete execution calls `Engine::reverse_read` and returns an owned compact result; eager execution runs the engine op and returns an owned result. Traced execution records `Reverse` as a materializing command; reverse is not in `InputView`, so it never folds to a metadata view.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### tril

Lower triangle of the two leading axes relative to diagonal `k`.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `tril_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes the mask through `tril_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `tril`; `tril_into` exists on the concrete layer only

### triu

Upper triangle of the two leading axes relative to diagonal `k`.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `triu_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes the mask through `triu_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `triu`; `triu_into` exists on the concrete layer only

### extract_diag

Extract the diagonal of axes `axis_a` and `axis_b` (signed).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. The extracted diagonal may be read as a view internally, but `extract_diag_into` writes independent destination storage: it validates the overwrite destination and rejects storage overlapping the input, computes the diagonal through `extract_diagonal_read`, and copies it with `copy_read_into` (one same-placement temporary); this is a materialize-and-copy route, not a direct write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `extract_diag`; `extract_diag_into` exists on the concrete layer only

### embed_diag

Embed axis `axis_a` of the receiver as the diagonal of a new axis pair; `axis_b` (signed, against the output rank) is the position of the inserted axis.

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `embed_diag_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes the embedded diagonal including all structural zeros through `embed_diagonal_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `embed_diag`; `embed_diag_into` exists on the concrete layer only

### slice

Static strided slice (`SliceConfig`).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Concrete execution calls `Engine::slice_read` and returns an owned compact result. Eager execution shares the retained container as a view without copying. Traced execution records `Slice`: the compiler folds it as a metadata input view when its single consumer reads through a view, reads a standalone borrowed input as a view via `view_backend_op`, and otherwise materializes.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### pad

Pad with edge and interior padding (`PadConfig`).

- Options: none
- Output: `V`
- Dtypes: Any numeric dtype the engine supports for the operation; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `pad_into` is a concrete-layer materialize-and-copy route: it validates the overwrite destination, computes all padded regions (including nonzero edge and interior padding) through `pad_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates the source. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `pad`; `pad_into` exists on the concrete layer only

### gather

XLA-style gather (`GatherConfig`); `indices` is an integer tensor of any representation.

- Options: none
- Output: `V`
- Dtypes: Operand: any dtype; indices: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `gather_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, result shape (from the gather configuration and operand/index shapes), writable storage, placement and non-overlap with the operand and indices before the provider runs, computes the gather through `gather_read`, and copies the result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, dimension numbers and clamping of out-of-range index values; the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `gather`; `gather_into` exists on the concrete layer only
  - `gather_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### scatter

XLA-style scatter (`ScatterConfig`); `indices` and `updates` may have any representation.

- Options: none
- Output: `V`
- Dtypes: Operand and updates share a dtype; indices: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `scatter_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, operand shape, writable storage, placement and non-overlap with the operand, indices and updates before the provider runs, computes the scatter through `scatter_read`, and copies the complete result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, dimension numbers, clamping of out-of-range indices and duplicate-index semantics; every untouched element equals the allocating result even when the destination initially holds garbage, and the additive scatter within the operation does not enable `Dest::Accumulate`. The base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `scatter`; `scatter_into` exists on the concrete layer only
  - `scatter_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### dynamic_slice

Slice of `sizes` starting at the run-time `starts` (an integer vector).

- Options: none
- Output: `V`
- Dtypes: Operand: any dtype; starts: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `dynamic_slice_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, result shape (`sizes`), writable storage, placement and non-overlap with the operand and starts before the provider runs, computes the slice through `dynamic_slice_read`, and copies the result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, range clamping and empty-selection behavior; the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `dynamic_slice`; `dynamic_slice_into` exists on the concrete layer only
  - `dynamic_slice_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### dynamic_update_slice

Copy of the receiver with `update` written at the run-time `starts`.

- Options: none
- Output: `V`
- Dtypes: Operand and update share a dtype; starts: an integer dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `dynamic_update_slice_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, operand shape, writable storage, placement and non-overlap with the operand, update and starts before the provider runs, computes the updated tensor through `dynamic_update_slice_read`, and copies the complete result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation and start clamping; every untouched element equals the allocating result even when the destination initially holds garbage, and the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: not available
  - `dynamic_update_slice_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### concatenate

Concatenate `inputs` along `axis` (signed). Called as `CoreOps::concatenate(&[&a, &b], axis, exec)`.

- Options: none
- Output: `V`
- Dtypes: All inputs share a dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `concatenate_into` is the associated concrete-layer materialize-and-copy route: it validates the overwrite destination against every input, concatenates along the signed axis through `concatenate_read`, and copies the result with `copy_read_into` (one same-placement temporary); it is not a direct destination write and never mutates any input. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `concatenate`; `concatenate_into` exists on the concrete layer only

### convert

Checked dtype conversion along tenferro's promotion lattice. The result is a dtype-erased `Tensor` because its dtype is a run-time value.

- Options: none
- Output: `tenferro_tensor::Tensor`
- Dtypes: Any source dtype the conversion supports; the result has dtype `to`.
- Layout: Every receiver is read through `TensorRead` by the engine's `*_read` entry: an owned tensor, a typed tensor and a borrowed view reach the same body. CPU reads a supported strided or offset view in place and does not gather it first. A backend whose conversion kernel takes one flat span (CUDA's `Convert`) gathers a borrowed view once into compact storage of the same placement and dtype; a backend without such a conversion route reports an error rather than falling back to the host. `convert_into` validates the overwrite destination against the input shape and the runtime-selected result dtype `to` through the erased write face before any provider work, runs the allocating `convert` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from `to` is rejected before writing. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### cast

Explicit, possibly lossy dtype projection. The result is a dtype-erased `Tensor` because its dtype is a run-time value.

- Options: none
- Output: `tenferro_tensor::Tensor`
- Dtypes: Any source dtype the conversion supports; the result has dtype `to`.
- Layout: Every receiver is read through `TensorRead` by the engine's `*_read` entry: an owned tensor, a typed tensor and a borrowed view reach the same body. CPU reads a supported strided or offset view in place and does not gather it first. A backend whose conversion kernel takes one flat span (CUDA's `Convert`) gathers a borrowed view once into compact storage of the same placement and dtype; a backend without such a conversion route reports an error rather than falling back to the host. `cast_into` validates the overwrite destination against the input shape and the runtime-selected result dtype `to` through the erased write face before any provider work, runs the allocating `cast` route into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route, not a direct destination write. An input-typed destination whose dtype differs from `to` is rejected before writing. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### scale_real

Multiply by a real scalar.

- Options: none
- Output: `V`
- Dtypes: f32, f64, Complex32 or Complex64; the result has the input dtype.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `scale_real_into` validates the overwrite mode and destination before any provider work, then converts the factor with the same rules as the allocating route. It runs the allocating `scale_real` route (scalar multiply on the same device, including engines that do not override `Engine::scale_read_into`) into one same-device result temporary and copies it through the engine's validated `copy_read_into` path; integer dtypes and the unsupported `Bool` case behave like the allocating route. It is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### scale_complex

Multiply by a complex scalar.

- Options: none
- Output: `V`
- Dtypes: Complex32 or Complex64.
- Layout: Every operand is read through `TensorRead` by the engine's `*_read` entry: owned, borrowed, typed and strided inputs reach the same body. Implicit broadcasting is a zero-stride view, never a copy. Whether a strided or negative-stride view is read in place or gathered once (same placement and dtype) is the engine's documented choice for that kernel. `scale_complex_into` validates the overwrite mode and destination before any provider work, then converts the complex factor (rejecting non-complex dtypes) with the same rules as the allocating route. It runs the allocating `scale_complex` route on the same device, including engines that do not override `Engine::scale_read_into`, into one same-device result temporary and copies it through the engine's validated `copy_read_into` path. It is a materialize-and-copy route, not a direct destination write. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### softmax

Softmax along `axis` (signed). `softmax_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `softmax_into` calls the same provider route as `softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the input placement, and not overlap the input; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `softmax`; `softmax_into` exists on the concrete layer only
  - `softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### log_softmax

Log-softmax along `axis` (signed). `log_softmax_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: f32 or f64.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `log_softmax_into` calls the same provider route as `log_softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the input placement, and not overlap the input; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `log_softmax`; `log_softmax_into` exists on the concrete layer only
  - `log_softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### masked_softmax

Softmax along `axis` over the entries where `mask` is true. `masked_softmax_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: Input f32 or f64; mask `bool` of any representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `masked_softmax_into` calls the same provider route as `masked_softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and mask, and not overlap either operand; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `masked_softmax`; `masked_softmax_into` exists on the concrete layer only
  - `masked_softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### masked_log_softmax

Log-softmax along `axis` over the entries where `mask` is true. `masked_log_softmax_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: Input f32 or f64; mask `bool` of any representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `masked_log_softmax_into` calls the same provider route as `masked_log_softmax` (the CPU fused `SoftmaxRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its row-reduction scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and mask, and not overlap either operand; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `masked_log_softmax`; `masked_log_softmax_into` exists on the concrete layer only
  - `masked_log_softmax_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### take_along_axis

Gather along `axis` (signed) with per-position integer `indices`.

- Options: none
- Output: `V`
- Dtypes: Input: any dtype; indices: an integer dtype.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `take_along_axis_into` accepts only `Dest::Overwrite` and is a concrete-layer materialize-and-copy route: it validates destination mode, dtype, result shape (the operand shape with `indices.shape[axis]` along `axis`), writable storage, placement and non-overlap with the operand and indices before the provider runs, runs the same composite gather route as `take_along_axis`, and copies the result with the engine's `copy_read_into` (one same-placement temporary). It preserves the allocating operation's index representation, signed axis normalization and out-of-range index behavior; the base operand is never mutated. The temporary and copy path do not transfer devices; a provider or copy failure after validation leaves the destination contents unspecified. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `take_along_axis`; `take_along_axis_into` exists on the concrete layer only
  - `take_along_axis_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### layer_norm

Layer normalization over `axis` (signed) with optional affine `weight` and `bias`. `layer_norm_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: f32 or f64; weight and bias share the input representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `layer_norm_into` calls the same provider route as `layer_norm` (the CPU fused `NormRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's row-statistic and reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and any supplied weight or bias, and not overlap them; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `layer_norm`; `layer_norm_into` exists on the concrete layer only
  - `layer_norm_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### rms_norm

RMS normalization over `axis` (signed) with optional affine `weight` and `bias`. `rms_norm_into` overwrites a destination.

- Options: none
- Output: `V`
- Dtypes: f32 or f64; weight and bias share the input representation.
- Layout: Composed from core primitives inside the engine; operands are read through `TensorRead` and intermediates are engine allocations. A fused engine kernel is used when the engine offers one. `rms_norm_into` calls the same provider route as `rms_norm` (the CPU fused `NormRow` kernel when available, otherwise the shared composite reference) into a same-device, output-sized result temporary, then overwrites `dest` through the engine's validated `copy_read_into` path. The provider's row-statistic and reduction scratch is separate from that output temporary and from `dest`; on the CPU the fused kernel takes its scratch from the engine pool. `dest` must have the input shape and dtype, share the placement of the input and any supplied weight or bias, and not overlap them; invalid modes and metadata are rejected before the provider runs or any write occurs, and `Dest::Overwrite` never reads the old destination. The temporary and copy path do not transfer devices. A provider or copy failure after validation leaves the destination contents unspecified.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - traced and eager: only `rms_norm`; `rms_norm_into` exists on the concrete layer only
  - `rms_norm_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched

### select

Alias of `where_select` with the condition as the first argument.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Traced `TracedTensor::select` aliases `where_select` (recorded as `Select`); eager `EagerSession::select` aliases `where_select`. No concrete method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: use `where_select`

### stack

Stack equally shaped tensors along a new signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Traced `TracedTensor::stack` reshapes each input and records `Concatenate`; eager `EagerSession::stack` reshapes and concatenates on the session engine. No concrete method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `reshape` and `concatenate`

### index_select

Select positions along a signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Traced `TracedTensor::index_select` records `Gather` with a host-built index tensor; eager `EagerSession::index_select` calls `gather` on the session engine. No concrete method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `gather`

### slice_axis

Slice a range along a signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Traced `TracedTensor::slice_axis` lowers through the slice builder to `Slice`; eager `EagerSession::slice_axis` lowers through the slice builder to `slice`. No concrete method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `slice`

### take_axis

Take the listed positions along a signed axis.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Traced `TracedTensor::take_axis` aliases `index_select` (`Gather`); eager `EagerSession::take_axis` aliases `index_select`. No concrete method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete: not available; use `gather`

### take_rows

Take the listed rows of a matrix.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Eager-only helper: `EagerSession::take_rows` forwards to `take_axis(axis 0)` -> `index_select` -> `gather`. No concrete or traced method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and traced: not available

### take_cols

Take the listed columns of a matrix.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Eager-only helper: `EagerSession::take_cols` forwards to `take_axis(axis 1)` -> `index_select` -> `gather`. No concrete or traced method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and traced: not available

### take_block

Take a block given row and column positions.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Eager-only helper: `EagerSession::take_block` composes `take_rows` and `take_cols` (`gather` twice). No concrete or traced method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and traced: not available

### dynamic_truncate

Truncate a signed axis to a run-time size.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Traced-only graph op: `TracedTensor::dynamic_truncate` records `DynamicTruncate { axis }`. No concrete or eager method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and eager: not available

### pad_to_match

Zero-pad a signed axis to the size of a reference tensor.

- Options: none
- Output: `V`
- Dtypes: See the method documentation.
- Layout: Traced-only graph op: `TracedTensor::pad_to_match` records `PadToMatch { axis }`. No concrete or eager method is registered.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - concrete and eager: not available

### reduce_sum_keepdims

Sum over `axes` (`None`: every axis), keeping each reduced axis with length 1.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::reduce_sum_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: As `reduce_sum`; the result has the input dtype.
- Layout: Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_sum_keepdims_into` normalizes the signed axes with the same rules as `reduce_sum_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_mean_keepdims

Arithmetic mean over `axes` (`None`: every axis), keeping each reduced axis with length 1.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::reduce_mean_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: As `reduce_mean`; the result has the input dtype.
- Layout: Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_mean_keepdims_into` normalizes the signed axes with the same rules as `reduce_mean_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_max_keepdims

Maximum over `axes` (`None`: every axis), keeping each reduced axis with length 1.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::reduce_max_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: As `reduce_max`; the result has the input dtype.
- Layout: Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_max_keepdims_into` normalizes the signed axes with the same rules as `reduce_max_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_min_keepdims

Minimum over `axes` (`None`: every axis), keeping each reduced axis with length 1.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::reduce_min_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: As `reduce_min`; the result has the input dtype.
- Layout: Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_min_keepdims_into` normalizes the signed axes with the same rules as `reduce_min_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### reduce_prod_keepdims

Product over `axes` (`None`: every axis), keeping each reduced axis with length 1.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::reduce_prod_keepdims(&self, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: As `reduce_prod`; the result has the input dtype.
- Layout: Composed from core primitives; the operand is read through `TensorRead` and intermediates are engine allocations. `reduce_prod_keepdims_into` normalizes the signed axes with the same rules as `reduce_prod_keepdims`, computes the exact output metadata (including keepdims where applicable), validates the overwrite destination before provider work, runs the existing allocating reduction lowering into one same-device result temporary, and copies it into the destination through the engine's validated `copy_read_into` path; it is a materialize-and-copy route because the provider exposes no reduction read-into hook. Empty-domain and dtype admission errors match the allocating entry and leave the destination untouched. Accumulation and scaled updates are not declared. See `docs/design/output-modes.md`.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### expand_dims

Insert axes of length 1 at the signed positions `axes` of the result.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::expand_dims(&self, &[isize]) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: Any dtype the engine can reshape.
- Layout: Composed from `reshape`: concrete execution calls the reshape path and returns an owned compact copy; eager execution shares a retained view when the retained layout can express the reshaped layout and otherwise materializes; traced execution builds `Reshape` and follows its conditional fold, borrowed-view and last-use in-place routes.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### squeeze

Remove the listed axes, each of which must have length 1.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::squeeze(&self, &[isize]) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: Any dtype the engine can reshape.
- Layout: Composed from `reshape`: concrete execution calls the reshape path and returns an owned compact copy; eager execution shares a retained view when the retained layout can express the reshaped layout and otherwise materializes; traced execution builds `Reshape` and follows its conditional fold, borrowed-view and last-use in-place routes.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### moveaxis

Move the axes `source` to the positions `destination`, keeping the other axes in order.

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::moveaxis(&self, &[isize], &[isize]) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: Any dtype the engine can transpose.
- Layout: Composed from `transpose`: concrete execution calls the transpose path and returns an owned compact copy; eager execution shares a retained view; traced execution builds `Transpose` and follows its metadata fold and borrowed-view routes, materializing otherwise.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### zeros_like

Zero-filled tensor with the shape and dtype of the receiver (`false` for `Bool`).

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::zeros_like(&self) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: Any built-in dtype (f32, f64, Complex32, Complex64, i32, i64, bool); external scalars return `InvalidArgument`.
- Layout: Reads only the receiver's shape and dtype metadata; elements are never read and nothing is read back to host. Allocates on the engine in use.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### ones_like

One-filled tensor with the shape and dtype of the receiver (`true` for `Bool`).

- Options: none
- Output: `V`
- Signature (traced): `pub fn tenferro_runtime::traced::TracedTensor::ones_like(&self) -> tenferro_runtime::error::Result<tenferro_runtime::traced::TracedTensor>`
- Dtypes: Any built-in dtype (f32, f64, Complex32, Complex64, i32, i64, bool); external scalars return `InvalidArgument`.
- Layout: Reads only the receiver's shape and dtype metadata; elements are never read and nothing is read back to host. Allocates on the engine in use.
- Errors: `Validation`, `Unsupported`
- Omissions: none

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E04 | retained | `tenferro_runtime::TraceContext`<br>`tenferro_runtime::GraphCompiler::compile`<br>`tenferro_runtime::Runtime::prepare`<br>`tenferro_runtime::Runtime::run`<br>`tenferro_runtime::TraceContext::finish` | trace, compile, prepare and run lifecycle | lifecycle \| builder | `tenferro_runtime::{trace, graph, runtime}` | program construction and execution are not tensor operations; their shapes are fixed by the runtime lifecycle tests | the runtime lifecycle tests; no automated signature gate (the former snapshot diff was removed in #2663) | kept |
| E05 | retained | `tenferro_tensor::Tensor::shape`<br>`tenferro_tensor::Tensor::dtype`<br>`tenferro_tensor::TypedTensor::as_view`<br>`tenferro_tensor::TypedTensorView::transpose_view`<br>`tenferro_tensor::TypedTensorView::slice_view`<br>`tenferro_runtime::TracedTensor::rank`<br>`tenferro_runtime::TracedTensor::sym_size`<br>`tenferro_runtime::TracedTensor::axis_sym_dim`<br>`tenferro_runtime::TracedTensor::shape_of` | descriptor-only operations and metadata queries | metadata \| view | `tenferro_tensor, tenferro_runtime::traced` | they never touch element data, so they take no engine and are not operations of the grammar | tenferro-runtime `metadata_queries_and_views_do_not_copy` (pointer identity) | kept |
| E06 | retained | `tenferro_cpu::with_borrowed_cpu_engine`<br>`tenferro_tensor::Dest::into_accumulation`<br>`num_complex::Complex` | approved external types and owner-scoped doc-hidden bridges | bridge \| external type | `tenferro_cpu, tenferro_tensor::dest` | the lane bridge lets tenferro-linalg reach the lane engine (#2552 S2b); into_accumulation maps a Dest to the backend accumulation descriptor (#2552 Q3); num_complex is the public complex scalar | listed symbol by symbol in api/allowlist.txt; the bridges are #[doc(hidden)] | kept while the owners need the bridge |
| E09 | retained | `tenferro_linalg::Error` | domain errors of an operation-family crate | error \| domain | `the owning family crates` | a family crate reports its domain errors; the grammar's operations wrap them (concrete: tenferro_tensor::Error::Extension, traced/eager: tenferro_runtime::Error::Extension) as the `source()` of the layer error | the error-cause tests of each family | kept |
| E10 | retained | `tenferro_tensor::Engine`<br>`tenferro_tensor::TensorDot`<br>`tenferro_tensor::TensorDot::dot_general_read_into_accum`<br>`tenferro_tensor::Engine::axpby_read_into_accum`<br>`tenferro_tensor::Engine::norm_read`<br>`tenferro_tensor::Engine::scale_read_into`<br>`tenferro_linalg::provider::LinalgBackend` | backend and provider traits and their read/accumulate hooks | provider contract \| trait | `tenferro_tensor::backend, tenferro_linalg::provider` | a provider-facing contract, not the user grammar (#3017 decision (a)): the family provider traits live in a `provider` module and leave the crate root and the prelude, and a new hook name must be `op` + `_read` [`_into` [`_accum`]]; existing hooks outside that grammar (`svd_full`, `*_with_options`, ...) are grandfathered and listed by `--report` | the backend contract tests of each crate; scripts/check-api-added-names.py (hook grammar on added names, no provider trait but `Engine` in a prelude) | kept |
| E16 | retained | `tenferro_ad::TracedTensorAdExt::checkpoint`<br>`pub fn tenferro_runtime::traced::TracedTensor::checkpoint(&mut self, &mut tenferro_runtime::graph::compiler::GraphCompiler, &tenferro_runtime::runtime::machinery::handle::Runtime, &mut dyn tenferro_runtime::runtime::machinery::engine::ExecutionEngine) -> tenferro_runtime::error::Result<()>` | checkpointing a traced tensor (`TracedTensor::checkpoint`, declared by `TracedTensorAdExt`): compile, prepare and run the recorded prefix now and keep its value | lifecycle \| traced method | `tenferro_ad::traced` | a traced-layer method that runs the graph, so it takes the compiler, the runtime and the execution engine; it is a lifecycle step (E04), not a tensor operation of the grammar, and has no registry row (#3017 evidence row 1) | tenferro-ad `tests/integration/checkpoint.rs` | the checkpoint moves to the runtime lifecycle (prepare/run) or to an eager session method |
| E17 | retained | `tenferro_tensor::backend::index_select`<br>`tenferro_tensor::backend::stack` | provider-side free functions over an engine: `index_select(exec, ..)` and `stack(exec, ..)` | provider helper \| free function | `tenferro_tensor::backend` | helpers for backend and runtime implementors that take the engine first (the retired convention); the user spellings are `TracedTensor::index_select`/`stack` and the eager session methods (#3017 evidence row 2) | tenferro-tensor `src/tests/backend_default_read_tests.rs` | made crate-private or moved behind the provider module when no other crate calls them |
| E18 | retained | `tenferro_cpu::CpuEngine::copy_into` | typed strided copy on the CPU engine | engine method \| copy | `tenferro_cpu::engine` | an `_into` without `Dest`: an engine-level typed view copy used by CPU kernels, not a tensor operation of the grammar (#3017 evidence row 3) | tenferro-cpu `src/tests/cpu_tests/managed_copy_boundaries.rs` | renamed, or replaced by a `Dest` form, when the engine method surface is revised |
| E19 | retained | `tenferro_tensor::TensorElementwise`<br>`tenferro_tensor::TensorAnalytic`<br>`tenferro_tensor::TensorStructural`<br>`tenferro_tensor::TensorReduction`<br>`tenferro_tensor::TensorDot`<br>`tenferro_tensor::SessionCachedDot`<br>`tenferro_tensor::TensorIndexing`<br>`tenferro_tensor::TensorViewCanonicalization`<br>`tenferro_tensor::TensorFusion`<br>`tenferro_tensor::TensorBuffer`<br>`tenferro_tensor::TensorDeviceTransfer`<br>`tenferro_tensor::TensorBackendOps` | tracking row: the provider traits of tenferro-tensor are still re-exported at the crate root | provider contract \| tracking | `tenferro_tensor::backend` | decision (a) of #3017 moves provider traits out of the user paths; tenferro-tensor's `backend` module is its provider module, and its traits are named through the crate root by every backend and family crate, so that relocation is a separate change. `Engine` stays at the root and in the preludes: it is the `exec` type of the grammar. The hook grammar already applies to these traits | scripts/check-api-added-names.py treats `tenferro_tensor::backend` as a provider module | the root re-exports are removed and the consumers import from `tenferro_tensor::backend` |
| E24 | retained | `tenferro_gpu::cuda::raw::Session::module`<br>`tenferro_gpu::cuda::raw::ModuleHandle::artifact_key`<br>`tenferro_gpu::cuda::raw::ModuleHandle::function`<br>`tenferro_gpu::cuda::raw::ModuleHandle::launch` | foreign-source CUDA module compilation and launch inside the raw session (`Session::module` and `ModuleHandle`) | raw CUDA interop \| module lifecycle | `tenferro_gpu::cuda::raw` | Distinct from `module_id`: not `ExtensionModule::module_id` (runtime extension identifier): public foreign-source CUDA compilation entry point requested by #3036, #3035, and #2991 item 5 that compiles caller-owned CUDA source through the runtime's bounded persistent artifact cache (`TENFERRO_CUDA_ARTIFACT_CACHE`) with explicit `ModuleOptions::fmad`, caches loaded modules per `CudaRuntime`, and launches on the raw session stream; not a tensor operation of the three-layer grammar | tenferro-gpu `src/cuda/foreign_module/tests.rs` (host fake-compiler unit tests) and `tests/seam_raw.rs::foreign_module_persists_across_processes_via_artifact_cache` (CUDA device test) | kept |
| E25 | retained | `tenferro_gpu::cuda::raw::Session::alloc_bytes_uninit`<br>`tenferro_gpu::cuda::raw::Session::alloc_output_uninit`<br>`tenferro_gpu::cuda::raw::UninitOutput::raw_ptr`<br>`tenferro_gpu::cuda::raw::UninitOutput::with_ptr`<br>`tenferro_gpu::cuda::raw::UninitOutput::shape`<br>`tenferro_gpu::cuda::raw::UninitOutput::byte_len`<br>`tenferro_gpu::cuda::raw::UninitOutput::assume_init` | uninitialized raw CUDA session allocations (`Session::alloc_bytes_uninit`, `Session::alloc_output_uninit`, and `UninitOutput`) | raw CUDA interop \| allocation lifecycle | `tenferro_gpu::cuda::raw` | public uninitialized device allocation entries requested by #3065 next to `Session::alloc_bytes` and `Session::alloc_output`, backed by `t4a_cuda_runtime::RawScope::alloc_uninit` without enqueuing `cuMemsetD8Async`; `UninitOutput` exposes only the raw device pointer, shape, and byte length and converts to `TypedTensor` exclusively through `unsafe fn assume_init(self)` (`MaybeUninit`-style); not a tensor operation of the three-layer grammar | tenferro-gpu `src/cuda/raw/tests.rs` (host boundary validation), `UninitOutput` doctests (`compile_fail,E0521` and `compile_fail,E0308`), and `tests/seam_raw.rs` (`uninit_output_written_on_session_stream_reads_back_unchanged`, `uninit_allocations_submit_zero_memsets_and_free_when_dropped_unwritten`, `zeroed_alloc_bytes_and_alloc_output_zero_fill_and_increment_counter`) | kept |
| E26 | retained | `tenferro_cpu::with_cpu_engine`<br>`tenferro_cpu::CpuEngine::uninit_output` | pooled host outputs for extension kernels: recognizing the CPU engine behind a generic `Engine` (`with_cpu_engine`) and taking an uninitialized output from its buffer pool (`CpuEngine::uninit_output`) | extension interop \| allocation lifecycle | `tenferro_cpu::engine` | #2694 step 2: an extension kernel generic over its engine needs the CPU counterpart of `tenferro_gpu::cuda::raw::with_cuda_engine` and a pooled `UninitOutput` (the public replacement of `tenferro_cpu_basic::PooledUninitOutput`); engine downcast and buffer allocation are not tensor operations of the three-layer grammar | the doctests of `with_cpu_engine` and `CpuEngine::uninit_output`, and `tests/run-extension-authoring-fixture.sh` (the `fixture.pooled.v1` family takes its output from the caller's pool through both and checks pool return) | kept |
| E27 | retained | `tenferro_cpu::validate_cpu_host_read`<br>`tenferro_cpu::validate_cpu_host_write` | CPU host-admission checks for extension kernels (`validate_cpu_host_read`, `validate_cpu_host_write`) | provider helper \| free function | `tenferro_cpu::dot_runtime` | an extension that runs its own CPU kernel on `TensorRead` / `TensorWrite` operands applies the CPU admission rule (the payload must be host memory; no implicit transfer or synchronization) with the same error as the built-in CPU operations; they validate operands and are not tensor operations of the grammar. They were `#[doc(hidden)]` and become documented so out-of-tree extensions such as einsum use only the public API (#2694); no signature changed | tenferro-cpu `tests/integration/host_admission.rs` and the doctests of both functions | kept while extension crates run CPU kernels on borrowed operands |
| E28 | retained | `tenferro_runtime::PreparedOperationExecutor`<br>`tenferro_runtime::PreparedOperationExecutor::execute`<br>`tenferro_runtime::PreparedOperationExecutor::execute_into`<br>`tenferro_runtime::PreparedOperationExecutor::execute_on_borrowed_engine`<br>`tenferro_runtime::PreparedOperationExecutor::supports_borrowed_engine`<br>`tenferro_runtime::PreparedOperationExecutor::supports_subprograms`<br>`tenferro_runtime::PreparedOperationExecutor::destination_modes` | the execution bridge an extension provider attaches to a prepared operation (`PreparedOperationExecutor`, held as `PreparedOperationExecutorHandle`) | provider contract \| trait | `tenferro_runtime::runtime::contract::capability` | an extension-implementor contract, not the user grammar: the runtime calls these methods when it runs a prepared plan built with `PreparedOperationPlan::executable`, and the methods are implemented by `define_extension_runtime!` or by hand (`tenferro-ext-tropical`, `tenferro-ext-sparse`); it was `#[doc(hidden)]` and becomes documented so out-of-tree extensions use only the public API (#2694); no signature changed | tenferro-runtime `src/runtime/tests/capability.rs`, `tests/integration/runtime_preparation_api.rs` and the doctests of `PreparedOperationExecutor` and `PreparedOperationExecutorHandle` | kept while extension providers hand executable plans back to the runtime |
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
| E42 | retained | `tenferro_xla::kernel_count::count_unfused_stablehlo_ops`<br>`tenferro_xla::kernel_count::count_optimized_hlo_kernels` | kernel counts of the XLA fusion report: unfused StableHLO ops of a lowered module, and launches left in the ENTRY computation of XLA's optimized HLO dump | diagnostic \| report | `tenferro_xla::kernel_count` | #3183: the XLA fusion report (#3181 D6) records the kernel count before and after XLA optimization; both functions inspect a lowered module or an HLO text dump and are not tensor operations of the three-layer grammar (no tensor inputs, exec or destination) | tenferro-xla `kernel_count::tests`, the integration test `kernel_count_report`, and the doctests of both functions | kept while the XLA fusion report is produced from tenferro-xla |
| E43 | retained | `tenferro_gpu::cuda::CudaEngine::import_dlpack`<br>`tenferro_gpu::cuda::CudaEngine::import_dlpack_typed`<br>`tenferro_gpu::cuda::dlpack::DlpackTensor::from_raw`<br>`tenferro_gpu::cuda::dlpack::DlpackTensor::into_raw`<br>`tenferro_gpu::cuda::dlpack::ForeignLease::outstanding`<br>`tenferro_gpu::cuda::dlpack::ForeignLease::released` | zero-copy import of a foreign CUDA allocation through DLPack (`CudaEngine::import_dlpack`/`import_dlpack_typed`), ownership of the producer's descriptor (`DlpackTensor::from_raw`/`into_raw`) and release observation (`ForeignLease::outstanding`/`released`) | device interop \| foreign memory | `tenferro_gpu::cuda::dlpack` | Distinct from `into_real`: #2815: a CUDA allocation owned by another library becomes a tenferro tensor without a device copy. Import, FFI descriptor ownership and producer release observation are interop and lifetime operations, not tensor operations of the three-layer grammar: they take no destination and no operation options. `DlpackTensor::into_raw` is the Rust raw-pointer handoff paired with `from_raw`, unrelated to the dtype conversion `into_real` | tenferro-gpu `cuda::dlpack::tests` (host), `tests/seam_dlpack.rs` (CUDA device, ignored by default) and the doctests of the six functions | kept while tenferro-gpu imports foreign CUDA memory through DLPack |
| E44 | retained | `tenferro_xla::XlaExecutor::compile`<br>`tenferro_xla::XlaExecutor::compile_compiled`<br>`tenferro_xla::XlaExecutable::stablehlo`<br>`tenferro_xla::XlaExecutable::run_many`<br>`tenferro_xla::XlaExecutable::run` | compile-once PJRT executable handle (`XlaExecutor::compile`/`compile_compiled` returning `XlaExecutable`, plus `XlaExecutable::stablehlo`/`run_many`/`run`) | peer executor \| compiled handle | `tenferro_xla::executor` | #3183: the XLA fusion report (#3181 D6) measures steady-state execution time separate from PJRT compilation time; `XlaExecutor::run_with_inputs` compiles on every call, so `compile`/`compile_compiled` return a reusable `XlaExecutable` handle that runs multiple inputs without recompiling. These are peer-executor lifecycle methods on `XlaExecutor`/`XlaExecutable`, not tensor operations of the three-layer grammar | tenferro-xla `executor::tests::default_executor_reports_missing_pjrt_before_dispatch`, `pjrt::execute::tests::validate_inputs_against_specs_checks_count_dtype_and_shape`, `tests/integration/public_api.rs`, `tests/integration/pjrt_execution.rs::pjrt_compiled_executable_runs_repeatedly_without_recompiling_when_configured`, `tests/integration/kernel_count_report.rs`, and the doctests of the five methods | kept while tenferro-xla exposes a compile-once PJRT executable handle |
| E45 | retained | `tenferro_tensor::fusible::FusibleBody::builder`<br>`tenferro_tensor::fusible::FusibleBody::dtype`<br>`tenferro_tensor::fusible::FusibleBody::input_count`<br>`tenferro_tensor::fusible::FusibleBody::output_count`<br>`tenferro_tensor::fusible::FusibleBodyBuilder::input`<br>`tenferro_tensor::fusible::FusibleBodyBuilder::apply`<br>`tenferro_tensor::fusible::FusibleBodyBuilder::finish` | builder and metadata of the fusible elementwise body an extension returns from `ExtensionOp::fusible_elementwise_body` | extension interop \| builder | `tenferro_tensor::fusible` | Distinct from `inputs`: #3346: an extension describes its forward computation as data for the planner. These methods construct and inspect that program; they take no tensor, engine or destination, so they are not tensor operations of the three-layer grammar. `FusibleBodyBuilder::input` names one input value of the program, unlike an `inputs` accessor that returns a list | tenferro-tensor `fusible::tests`, tenferro-runtime `fusible_body::tests` and `tests/integration/extension_fusible_body.rs`, the doctests of the seven functions, and `tests/run-extension-authoring-fixture.sh` | kept |
| E46 | retained | `tenferro_runtime::TraceContext::add_extension_with_subprograms`<br>`tenferro_runtime::program::SemanticProgramBuilder::add_extension_with_subprograms`<br>`tenferro_runtime::program::SemanticOperationView::subprogram_count`<br>`tenferro_runtime::ExtensionExecutionContext::with_subprograms`<br>`tenferro_runtime::ExtensionExecutionContext::subprogram_count`<br>`tenferro_runtime::ExtensionExecutionContext::run_subprogram_into`<br>`tenferro_runtime::ExtensionExecutionContext::run_subprogram`<br>`tenferro_runtime::ErasedExecutionContext::prepared_subprograms`<br>`tenferro_runtime::PreparedSubprograms::len`<br>`tenferro_runtime::PreparedSubprograms::is_empty` | attaching sub-programs to an extension operation and running them from its command (`docs/design/subprograms.md`) | lifecycle \| builder \| provider contract | `tenferro_runtime::{trace, program, extension_execution_context}` | #3345: an operation that takes a program as an argument is built by the trace and program builders and runs that program on the engine its extension command already holds; these attach, inspect and run a recorded program and are not tensor operations of the grammar | tenferro-runtime `tests/integration/subprogram_calls.rs`, `subprogram_prepare.rs`, `subprogram_run.rs`, `subprogram_fixed_point.rs` and the doctests of the methods | kept while extension operations carry sub-programs |
| E47 | retained | `tenferro_runtime::program::Subprogram::close`<br>`tenferro_runtime::program::SemanticProgramBuilder::inline` | turning a frozen program into a sub-program and applying a sub-program once while building a program (`docs/design/subprograms.md`) | lifecycle \| builder | `tenferro_runtime::program` | Distinct from `engine`: `inline` copies a sub-program into a builder and has nothing to do with `engine`, whose spelling is close. #3345 (approved in #2691): an AD rule turns a derivative program into the sub-program of an operation it emits, or inlines it; these build programs and are not tensor operations of the grammar | tenferro-runtime `program/subprogram/tests.rs`, tenferro-ad `tests/integration/subprogram_ad.rs` and the doctests of the methods | kept while extension operations carry sub-programs |

<!-- api-ops:core:end -->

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
| `reduce_sum_keepdims` | described | `reduce_sum_keepdims` |
| `reduce_mean_keepdims` | described | `reduce_mean_keepdims` |
| `reduce_max_keepdims` | described | `reduce_max_keepdims` |
| `reduce_min_keepdims` | described | `reduce_min_keepdims` |
| `reduce_prod_keepdims` | described | `reduce_prod_keepdims` |
| `expand_dims` | described | `expand_dims` |
| `squeeze` | described | `squeeze` |
| `moveaxis` | described | `moveaxis` |
| `zeros_like` | described | `zeros_like` |
| `ones_like` | described | `ones_like` |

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

### reduce_sum_keepdims

Sum over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::reduce_sum_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: As `reduce_sum`; the result has the input dtype.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::reduce_sum_keepdims`) and traced (`TracedTensor::reduce_sum_keepdims`) are registered in the `core` registry

### reduce_mean_keepdims

Arithmetic mean over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::reduce_mean_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: As `reduce_mean`; the result has the input dtype.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::reduce_mean_keepdims`) and traced (`TracedTensor::reduce_mean_keepdims`) are registered in the `core` registry

### reduce_max_keepdims

Maximum over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::reduce_max_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: As `reduce_max`; the result has the input dtype.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::reduce_max_keepdims`) and traced (`TracedTensor::reduce_max_keepdims`) are registered in the `core` registry

### reduce_min_keepdims

Minimum over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::reduce_min_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: As `reduce_min`; the result has the input dtype.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::reduce_min_keepdims`) and traced (`TracedTensor::reduce_min_keepdims`) are registered in the `core` registry

### reduce_prod_keepdims

Product over `axes` (`None`: every axis), keeping each reduced axis with length 1, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::reduce_prod_keepdims(&mut self, &tenferro_ad::EagerTensor, core::option::Option<&[isize]>) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: As `reduce_prod`; the result has the input dtype.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::reduce_prod_keepdims`) and traced (`TracedTensor::reduce_prod_keepdims`) are registered in the `core` registry

### expand_dims

Insert axes of length 1 at the signed positions `axes` of the result, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::expand_dims(&mut self, &tenferro_ad::EagerTensor, &[isize]) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: Any dtype the engine can reshape.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::expand_dims`) and traced (`TracedTensor::expand_dims`) are registered in the `core` registry

### squeeze

Remove the listed axes, each of which must have length 1, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::squeeze(&mut self, &tenferro_ad::EagerTensor, &[isize]) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: Any dtype the engine can reshape.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::squeeze`) and traced (`TracedTensor::squeeze`) are registered in the `core` registry

### moveaxis

Move the axes `source` to the positions `destination`, keeping the other axes in order, on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::moveaxis(&mut self, &tenferro_ad::EagerTensor, &[isize], &[isize]) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: Any dtype the engine can transpose.
- Layout: Composed from recorded eager operations on the session's engine, so reverse AD follows from them.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::moveaxis`) and traced (`TracedTensor::moveaxis`) are registered in the `core` registry

### zeros_like

Zero-filled untracked tensor with the shape and dtype of the input (`false` for `Bool`), on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::zeros_like(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: Any built-in dtype (f32, f64, Complex32, Complex64, i32, i64, bool); external scalars return `InvalidArgument`.
- Layout: Reads only the input's shape and dtype metadata and constructs an untracked constant on the session's engine; no gradient flows to the input.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::zeros_like`) and traced (`TracedTensor::zeros_like`) are registered in the `core` registry

### ones_like

One-filled untracked tensor with the shape and dtype of the input (`true` for `Bool`), on eager tensors.

- Options: none
- Output: `EagerTensor`
- Signature (eager): `pub fn tenferro_ad::EagerSession<'_>::ones_like(&mut self, &tenferro_ad::EagerTensor) -> tenferro_runtime::error::Result<tenferro_ad::EagerTensor>`
- Dtypes: Any built-in dtype (f32, f64, Complex32, Complex64, i32, i64, bool); external scalars return `InvalidArgument`.
- Layout: Reads only the input's shape and dtype metadata and constructs an untracked constant on the session's engine; no gradient flows to the input.
- Errors: `ContextMismatch`, `Validation`, `Unsupported`
- Omissions:
  - concrete (`CoreOps::ones_like`) and traced (`TracedTensor::ones_like`) are registered in the `core` registry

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
| E18 | retained | `pub const fn tenferro_ad::semantic_extension::SemanticLinearizeRequest<'a>::subprograms(self) -> &'a [tenferro_runtime::program::subprogram::Subprogram]`<br>`pub const fn tenferro_ad::semantic_extension::SemanticLinearizeRequest<'a>::subprogram_ad(self) -> tenferro_ad::semantic_extension::SubprogramAd<'a>`<br>`pub const fn tenferro_ad::semantic_extension::SemanticLinearTransposeRequest<'a>::subprograms(&self) -> &'a [tenferro_runtime::program::subprogram::Subprogram]`<br>`pub const fn tenferro_ad::semantic_extension::SemanticLinearTransposeRequest<'a>::subprogram_ad(&self) -> tenferro_ad::semantic_extension::SubprogramAd<'a>`<br>`pub const fn tenferro_ad::semantic_extension::SemanticPrimalVjpRequest<'a>::subprograms(&self) -> &'a [tenferro_runtime::program::subprogram::Subprogram]`<br>`pub const fn tenferro_ad::semantic_extension::SemanticPrimalVjpRequest<'a>::subprogram_ad(&self) -> tenferro_ad::semantic_extension::SubprogramAd<'a>`<br>`pub fn tenferro_ad::semantic_extension::SubprogramAd<'a>::jvp(&self, &tenferro_runtime::program::subprogram::Subprogram, &[bool]) -> core::result::Result<tenferro_ad::semantic_transform::SemanticAdProgram, tenferro_ad::semantic_transform::SemanticAdTransformError>`<br>`pub fn tenferro_ad::semantic_extension::SubprogramAd<'a>::vjp(&self, &tenferro_runtime::program::subprogram::Subprogram, &[bool], &[bool]) -> core::result::Result<tenferro_ad::semantic_transform::SemanticAdProgram, tenferro_ad::semantic_transform::SemanticAdTransformError>`<br>`pub fn tenferro_ad::semantic_transform::SemanticAdProgram::into_subprogram(self) -> core::result::Result<tenferro_runtime::trace_record::RecordedProgram, tenferro_runtime::program::error::ProgramFinishError>` | differentiating the sub-programs of an extension operation inside its AD rule (`docs/design/subprograms.md`) | extension AD \| rule request accessor \| transform | `tenferro_ad::{semantic_extension, semantic_transform}` | Distinct from `subprogram`: not `RecordedProgram::subprogram` (the program of one recording): `subprograms` lists the callees of the operation being differentiated and `subprogram_ad` is their AD access. #3345 (approved in #2691): the rule of an operation that carries a program needs that program and its derivatives under the active rule set and transform cache; these are program transforms, not tensor operations of the grammar | tenferro-ad `tests/integration/subprogram_ad.rs` (finite differences, adjoint identity and HVP for f64 and c64), `src/semantic_transform/tests.rs` and the doctests | kept while extension operations carry sub-programs |

<!-- api-ops:eager_ad:end -->
