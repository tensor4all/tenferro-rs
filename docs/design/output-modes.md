# Output Modes And Write Surfaces

This note records the output-update vocabulary shared by tensor, einsum, and
dot/GEMM APIs. Since the 0.12 call grammar (#2552) the public operation
spellings are generated from the operation registries; the authoritative list
of which operation declares which output mode is
[`docs/spec/generated/api-ops.md`](../spec/generated/api-ops.md).

## Public Suffix Vocabulary

| Form | Meaning |
| --- | --- |
| `op(..., exec) -> T` | Default options; the backend allocates the output. |
| `op_with(..., &opts, exec) -> T` | Explicit `XxxOptions`; the backend allocates the output. |
| `op_into(..., &opts, exec, dest) -> Result<()>` | Writes into a caller-provided `Dest`, only where the registry declares it. |
| `op_in_place(...)` | Destructive update in place: the consuming eager FFT (exception E01) or `FftExecutor`'s C2C FFT on a borrowed CPU or CUDA buffer (exception E23, no full-size intermediates). This is separate from `_into`. |

Whether an input is owned, borrowed, typed, or a strided view is the receiver
type (`Tensor`, `TensorRead`, `TypedTensor<T>`, `TypedTensorView<T>`), never a
suffix. There is no public `_read`, `_add_to`, or `_into_accum` operation name.

`_into` takes a `Dest`, whose mode is the output-update semantics:

| `Dest` | Meaning |
| --- | --- |
| `Dest::overwrite(out)` | Overwrite the caller output; the previous value is never read. |
| `Dest::accumulate(out)` | Read-modify-write, `out += op(...)`. |
| `Dest::scaled(out, alpha, beta)` | `out = alpha * op(...) + beta * out`; `beta = 0` never reads `out`. |

The load-bearing rule is that any semantic use of the previous output value is
visible in the `Dest` value, not hidden in the method. A mode the registry does
not declare for an operation is `Unsupported` before anything is written. All
`_into` paths validate output dtype and shape before writing and never resize
the destination.

## Dot And Einsum

`DotGeneralConfig` describes contraction dimensions only. Conjugation is an
operation option (`DotGeneralOptions`, `EinsumOptions::conj`); the
output-update coefficients are the `Dest` value. Einsum's `einsum_into` and
`ConcreteEinsumPlan::execute_into` declare `Overwrite`, `Accumulate`, and
`Scaled`.

Typed inputs take typed destinations (an owned `TypedTensor<T>` or a mutable
typed view) because the dtype is statically known; erased inputs take
`TensorWrite<'_>`, so dtype and view validation happen at the backend boundary.

## Provider Hooks

Backend and provider traits (`Engine`, `TensorDot`, `LinalgBackend`,
`FftBackend`) keep their own hook vocabulary; these are provider contracts
(exception E10), not public operation grammar:

| Hook form | Meaning |
| --- | --- |
| `op_read(...)` | Borrowed `TensorRead` inputs; output is allocated. |
| `op_read_into(..., out: TensorWrite)` | Borrowed inputs plus overwritten caller output. This is the main backend hook shape. |
| `op_read_into_accum(..., accum, out: TensorWrite)` | Dot/GEMM-only update, `out = alpha * op(lhs, rhs) + beta * out`, with `DotGeneralAccumulation` carrying conjugation flags and `alpha`/`beta`. |

The elementwise `add`, `sub`, `mul`, `div`, `neg` and `conj` declare `_into`
with `Dest::Overwrite` only, on the concrete and the eager layer
(`EagerSession::add_into` and siblings, #2701); the traced layer has none. An
eager destination is a caller-owned `Tensor`,
not an eager value, so while gradient recording is enabled a tracked operand or
an active trace capture is `Unsupported` before anything is written instead of
silently dropping the gradient (under `no_grad` they are plain values); an
eager `_into` never records a graph node.

A public `Dest::accumulate` or `Dest::scaled` on a dot/GEMM-shaped operation is
lowered onto the `_read_into_accum` hook (`Dest::into_accumulation`, exception
E06); there is no separate `_linear_into` vocabulary.

### Conjugated operands with a destination

`DotGeneralAccumulation` is the only carrier of the conjugation flags on the
destination path. `Dest::into_accumulation(dtype, lhs, rhs)` fills it, and the
same value goes to `dot_general_read_into_accum` or, with a plan slot, to
`dot_general_read_into_accum_cached`. The flags apply to the product only, and a
zero `beta` never reads the destination.

| Provider | Execution with either flag set |
| --- | --- |
| CPU (`f32`, `f64`, `c32`, `c64`) | Direct write to compact and strided host destinations. The flags are part of the plan key; coefficients and buffers are arguments of each call. |
| CUDA | Native flags. A compact destination is written directly; a strided one goes through a same-device compact scratch. The cached entry ignores the slot. |
| Provider using the trait defaults | Result-sized temporary, plus `conj_read` copies unless the provider overrides `dot_general_with_conj_read`; then a host update. A destination outside host memory is `Unsupported` before the provider runs. |
| Metal | `Unsupported`: it has no contraction yet. |

## Composite solution matrices

`inv_into`, `lstsq_into` and `pinv_into` run the algorithm of their allocating
entry and hand the destination to its last step: the solve against the identity,
the triangular solve, and the contraction `(v diag(s⁺)) uᴴ`. The identity, the QR
and SVD factors and the scaled products remain same-device intermediates, so a
destination does not make these calls allocation-free. The destination's shape,
dtype, overlap with the operands and residency on the executing engine are
checked before the first factorization. `full_piv_lu_solve_into`
is one provider call (`LinalgBackend::full_piv_lu_solve_read_into`). The registry
`layout` entry of each operation states when its last step copies instead of
writing directly.

| Entry | CUDA execution |
| --- | --- |
| `inv_into`, `lstsq_into` | The existing owned solve, then one device-local copy into the destination. |
| `pinv_into` | The contraction hook: an owned destination is written directly, a supported destination view goes through a compact device scratch. |
| `full_piv_lu_solve_into` | Intentionally `Unsupported`, like the allocating entry. |

A singular input of `inv_into` is a numerical failure on the CPU and leaves the
destination untouched. The CUDA forward solve does not check singularity, so
there the call reports no error and the destination receives the solver's
non-finite or meaningless values.

## Elementwise

`_into` writes are overwrite unless the `Dest` says otherwise. `_in_place`
methods are allowed only when the aliased input/output contract is explicitly
implemented and tested. Generic `*_into` kernels must not be assumed
alias-safe unless their owner documents that guarantee.
