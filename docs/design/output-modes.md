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
| CUDA | Native flags. An owned compact destination is written directly; a strided or offset destination view contracts into a same-device compact scratch and is copied once (capability `strided_output: FallbackCopy`). Host destinations, foreign allocations, read-only storage, view ranks above the copy ABI and non-contraction dtypes are refused before any operand is staged or destination written. The cached entry ignores the slot. |
| Provider using the trait defaults | Result-sized temporary, plus `conj_read` copies unless the provider overrides `dot_general_with_conj_read`; then a host update. A destination outside host memory is `Unsupported` before the provider runs. |
| Metal | `Unsupported` for every dtype, coefficient, conjugation flag and destination layout: it has no contraction yet. Metadata, read-only, dtype and allocation-domain errors are reported first, from metadata alone; nothing is allocated, submitted or written. |

## Composite solution matrices

`inv_into`, `lstsq_into` and `pinv_into` run the algorithm of their allocating
entry and hand the destination to its last step: the solve against the identity,
the triangular solve, and the contraction `(v diag(s⁺)) uᴴ`. The identity, the QR
and SVD factors and the scaled products remain same-device intermediates, so a
destination does not make these calls allocation-free. The destination's shape,
dtype, overlap with the operands and residency on the executing engine are
checked before the first factorization, as is the CUDA destination-view rank
limit of the contraction's copy ABI for `pinv_into`. `full_piv_lu_solve_into`
is one provider call (`LinalgBackend::full_piv_lu_solve_read_into`); its fallback
preflights destination writability and whether the executing engine can write the
destination before factorizing. The registry `layout` entry of each operation
states when its last step copies instead of writing directly.

| Entry | CUDA execution |
| --- | --- |
| `inv_into`, `lstsq_into` | The existing owned solve, then one device-local copy into the destination. |
| `pinv_into` | The contraction computes into an owned temporary; one device-local copy fills the destination only after the contraction submission succeeds, so an error leaves it untouched. |
| `full_piv_lu_solve_into` | Intentionally `Unsupported`, like the allocating entry. |

On a CUDA session the `pinv_into` preflight is `CudaEngine::preflight_dot_destination`
(`#[doc(hidden)] pub`, an owner-scoped bridge listed in `api/allowlist.txt`).
`tenferro-linalg` cannot depend on `t4a-cuda-kernels`, which defines the rank
limit of the CUDA dot copy ABI, so `tenferro-gpu` owns the destination admission
check and the linalg crate calls it through the optional CUDA bridge. The
preflight runs the dot write path's admission without writing: engine health,
destination writability, device residency and allocation ownership, the
destination-view rank limit, and the contraction dtype.

A singular input of `inv_into` is a numerical failure on the CPU and leaves the
destination untouched. The CUDA forward solve does not check singularity, so
there the call reports no error and the destination receives the solver's
non-finite or meaningless values.

## Composite normalization and softmax

`softmax_into`, `log_softmax_into`, `masked_softmax_into`,
`masked_log_softmax_into`, `layer_norm_into` and `rms_norm_into` accept only
`Dest::Overwrite`. Each runs the same provider route as its allocating entry
(the CPU fused `SoftmaxRow` or `NormRow` kernel when available, otherwise the
shared composite reference), then copies the same-device, output-sized result
temporary into the caller destination through the engine's validated
`copy_read_into` path. The provider's reduction or row-statistic scratch is
separate from that output temporary and from the destination; on the CPU the
fused kernel takes it from the engine pool. Destination shape, dtype,
placement and non-overlap with the operands are validated before the provider
runs, and invalid modes or metadata leave the destination untouched. The
temporary and copy path do not transfer devices. A provider or copy failure
after validation leaves the destination contents unspecified.

## Concrete indexing destinations

`gather_into`, `scatter_into`, `dynamic_slice_into`,
`dynamic_update_slice_into` and `take_along_axis_into` accept only
`Dest::Overwrite` and are concrete-layer materialize-and-copy routes. Each
validates destination mode, dtype, final result shape, writable storage,
placement and non-overlap with every operand before the provider runs, computes
the result through the same `*_read` or composite route as its allocating
entry, and copies the complete result with the engine's validated
`copy_read_into` path. They allocate one result-sized temporary on the same
placement; they are not direct destination writes and do not transfer devices.
Every defined result element is written: for `scatter_into` and
`dynamic_update_slice_into`, untouched elements equal the allocating result
even when the destination initially holds garbage, and the additive scatter
inside `scatter` does not enable `Dest::Accumulate`. The existing index
representations, dimension numbers, signed axes, range clamping, duplicate-index
semantics and empty selections are preserved; the base input is never mutated.
Traced and eager layers keep only the allocating forms. Unsupported destination
modes and invalid metadata or operands fail before any destination byte is
written. A provider or copy failure after validation leaves the destination
contents unspecified.

## Structural Results

The concrete-layer structural destinations `tril_into`, `triu_into`,
`extract_diag_into`, `embed_diag_into`, `pad_into` and `concatenate_into`
declare `Dest::Overwrite` only and are materialize-and-copy routes: each
validates the destination before computing (overwrite mode, dtype, writable
storage, placement compatibility, and storage disjoint from every input),
computes the result through the existing structural `*_read` entry, checks the
result shape, and copies it with the provider's `copy_read_into`. They allocate one result-sized temporary on the
same placement; they are not direct destination writes and do not transfer
devices. Every defined element is written, including structural zeros and
padded regions. `extract_diag_into` writes independent destination storage even
though an extracted diagonal can be read as a view internally; a destination
overlapping the input is rejected. Traced and eager layers keep only the
allocating forms. Unsupported destination modes and invalid dimensions fail
before any destination byte is written.

## Elementwise

`_into` writes are overwrite unless the `Dest` says otherwise. `_in_place`
methods are allowed only when the aliased input/output contract is explicitly
implemented and tested. Generic `*_into` kernels must not be assumed
alias-safe unless their owner documents that guarantee.

### Shared concrete destination validation (#3351)

Every concrete overwrite destination passes one shared preflight before any
provider work: the declared mode must be `Overwrite`, the target must be
writable, its dtype and (where the result metadata is known before execution)
shape must match the operation, the write view's reachable range and write
layout must be valid, the placement must match every input, and its storage must
be disjoint from every input. Safe view constructors already reject overlapping
mutable layouts and out-of-range views; the preflight re-checks borrowed
destinations and rejects cross-tensor allocation overlap through the storage
identity check. Typed destinations enforce the result dtype statically; erased
destinations are checked at run time. Rejected modes, metadata, placement,
read-only storage and overlap leave the destination unchanged, and an overwrite
never reads previous destination contents (including NaN).

The existing six elementwise overwrite methods (`add_into`, `sub_into`,
`mul_into`, `div_into`, `neg_into`, `conj_into`) use the shared preflight and
their direct provider `elementwise_read_into` hooks. The reusable typed and
erased sentinel cases live in
`crates/tenferro-runtime/src/api/tests/destination_into.rs`. Provider-specific
backend validation remains in the provider, which still owns its execution
layout and device checks; the concrete preflight adds the public boundary checks
above before the provider is entered.

### Reduction and keepdims overwrite destinations (#3358)

`reduce_sum_into`, `reduce_max_into`, `reduce_min_into`, `reduce_prod_into`,
`reduce_sum_squares_into`, `reduce_mean_into` and the five `*_keepdims_into`
variants declare `Dest::Overwrite` on the concrete layer only. Each normalizes
the signed axes with the same duplicate and range rules as the allocating
entry, computes the exact output shape from the allocating rules (including the
retained unit axes for keepdims), and validates the destination dtype, shape,
placement, write layout and overlap with the shared preflight before any
provider work. The existing allocating reduction lowering then runs into one
same-device result temporary and is copied into the destination through the
engine's validated `copy_read_into` path; the provider exposes no reduction
read-into hook, so these are materialize-and-copy routes. Reduction order,
accumulator dtypes, dtype admission and empty-domain behavior are unchanged from
the allocating entry; an invalid axis, shape, dtype or empty-domain error leaves
the destination untouched. Accumulation and scaled updates are not declared, and
no new keepdims operation or reduction algorithm is introduced.

### Result-typed overwrite destinations (#3357)

`abs_into`, `compare_into`, `where_select_into`, `convert_into` and `cast_into`
declare `Dest::Overwrite` on the concrete layer with destination types that
follow the result representation rather than the receiver dtype:

| Entry | Result dtype | Destination type |
|---|---|---|
| `abs_into` | real component dtype for complex inputs (`Complex64 -> f64`, `Complex32 -> f32`), otherwise the input dtype | typed real write (`TypedTensorWrite<T::Real>`) or erased `TensorWrite` |
| `compare_into` | `Bool` | typed `TypedTensorWrite<bool>` or erased `TensorWrite` |
| `where_select_into` | selected branch dtype | branch representation's write type (`Y::Repr::Write`) |
| `convert_into` | runtime-selected `to` after checked conversion | erased `TensorWrite` |
| `cast_into` | runtime-selected `to` after explicit projection | erased `TensorWrite` |

Each entry validates the destination shape, placement, overlap and result dtype
through the shared preflight before provider work, then runs the allocating
route into one same-device result temporary and copies it through
`copy_read_into`; they are materialize-and-copy routes. An input-typed
destination whose dtype differs from the result is rejected before writing.
Checked conversion and explicit projection keep their distinct conversion
lattice behavior: a refused checked conversion fails like the allocating entry
without touching the destination, while `cast_into` performs the explicit
projection requested by `to`.

### Binary, clamp and scalar-scaling overwrite destinations (#3356)

`add_into`, `sub_into`, `mul_into` and `div_into` keep their direct
`elementwise_read_into` provider hooks. `rem_into`, `pow_into`, `xlogy_into`,
`maximum_into`, `minimum_into` and `clamp_into` validate the broadcast result
shape and destination with the shared preflight before provider work, then run
the allocating route into one same-device result temporary and copy it through
`copy_read_into`; they are materialize-and-copy routes. The preflight uses the
full broadcast result shape (including unequal ranks and zero-stride broadcast
inputs), preserves the existing no-promotion rule (all operands share the
destination dtype), and rejects an invalid broadcast before touching the
destination.

`scale_real_into` and `scale_complex_into` validate the overwrite mode and the
destination with the shared preflight first, then convert the factor through the
existing `scale` helpers with the same rules as the allocating route
(`scale_complex_into` rejects non-complex dtypes there, before any write). Each
entry then runs the allocating `scale_real` / `scale_complex` route on the same
device, including engines that do not override `Engine::scale_read_into`, into
one same-device result temporary and copies it through `copy_read_into`; they
are materialize-and-copy routes, not direct destination writes. Integer dtypes
and the unsupported `Bool` case behave like the allocating route. All entries
declare `Dest::Overwrite` only.

### Same-dtype unary overwrite destinations (#3355)

`exp_into`, `sign_into`, `log_into`, `expm1_into`, `log1p_into`, `erf_into`,
`erfc_into`, `sin_into`, `cos_into`, `tanh_into`, `sqrt_into`, `rsqrt_into`,
`sigmoid_into`, `silu_into`, `softplus_into`, `gelu_into` and `gelu_tanh_into`
declare `Dest::Overwrite` on the concrete layer only, alongside the existing
`neg_into` and `conj_into`. Each validates the destination with the shared
preflight before provider work, then runs the same allocating `*_read` entry
(including the exact activation approximation and dtype/domain admission) into
one same-device result temporary and copies it into the destination through the
engine's validated `copy_read_into` path. They are materialize-and-copy routes,
not direct destination writes, because the provider exposes no read-into hook
for these operations; unsupported complex or integer inputs fail exactly like
the allocating entry and leave the destination untouched. `neg_into` and
`conj_into` keep their existing direct provider write signatures.

## View transforms and non-concrete entries (#3359)

The eight layout transformations intentionally have no `_into` spelling. Each
is classified in its family registry, and the generated destination matrix in
[`docs/spec/generated/api-ops.md`](../spec/generated/api-ops.md) records its
`view_transform` class and route. A metadata view in a traced schedule is not a
zero-copy promise for every input: the compiler folds a transform only when it
has one reading consumer and a view form exists.

| Entry | Route | Concrete result | Eager result | Traced/compiler route |
| --- | --- | --- | --- | --- |
| `reshape` | conditional view | Owned compact copy | Shared retained view when the layout is expressible, otherwise materializes | `Reshape` folds only from a compact engine result with no pending view; a standalone borrowed input is read as a view when expressible; a last-use owned compact tensor is relabeled in place; a strided/noncompact source materializes |
| `broadcast_in_dim` | metadata view | Owned compact copy of the broadcast values | Shared stride-0 retained view | Folds as a zero-stride metadata input view; a standalone borrowed input is read as a view; otherwise materializes |
| `transpose` | metadata view | Owned compact copy | Shared retained view | Folds as a metadata input view; a standalone borrowed input is read as a view; otherwise materializes |
| `reverse` | materializing | Owned compact copy | Engine result (materializes) | Materializing command; reverse has no metadata view form |
| `slice` | metadata view | Owned compact copy | Shared retained view | Folds as a metadata input view; a standalone borrowed input is read as a view; otherwise materializes |
| `expand_dims` | conditional view | Owned compact copy | Via `reshape`: shared retained view when expressible, otherwise materializes | Built from `reshape`: follows its conditional fold, borrowed-view and last-use in-place routes |
| `squeeze` | conditional view | Owned compact copy | Via `reshape`: shared retained view when expressible, otherwise materializes | Built from `reshape`: follows its conditional fold, borrowed-view and last-use in-place routes |
| `moveaxis` | metadata view | Owned compact copy | Via `transpose`: shared retained view | Built from `transpose`: follows its metadata fold and borrowed-view routes, materializing otherwise |

To copy a view into distinct storage, use a supported public copy operation:
`TypedTensorView::to_col_major()` for a strided or offset host view,
`TypedTensorView::duplicate()` for a compact host view, `Engine::to_contiguous_read`
on a `TensorRead` (the concrete erased path), or `EagerSession::duplicate_value`
on an eager value; `EagerTensor::into_value()` consumes an eager handle without
copying. Do not rely on a `_view` or layout transform to allocate writable
storage.

The ten entries without a concrete receiver are classified as `non_concrete`.
Their existing layer restrictions are preserved: `select`, `stack`,
`index_select`, `slice_axis` and `take_axis` are traced and eager only;
`take_rows`, `take_cols` and `take_block` are eager-only helpers; and
`dynamic_truncate` and `pad_to_match` are traced-only graph operations. Their
`into_rationale` and `layout` fields record the concrete omission and the
actual execution route (aliases to `where_select`, `reshape`/`concatenate`,
`gather`, `slice`, or the traced graph op). No destination spelling is
generated for any of them.

## Destructive aliasing exceptions

Every registered core and linalg operation declares
`destructive_aliasing: forbidden`. Their `_into` paths validate destination
storage and reject overlap with an input (`validate_read_into_destination` or
the equivalent linalg preflight) before writing. The only destructive in-place
spellings are the existing external FFT exceptions E01 (consuming eager
`fft_in_place`/`ifft_in_place`) and E23 (`FftExecutor` C2C FFT on a borrowed CPU
or CUDA buffer); they are `_in_place` forms of the external FFT family, not
`_into`, and are intentionally not added to the core or linalg registries.
External einsum and FFT registries stay source-compatible because
`destination_policy;` and its classification fields are optional in `api_ops!`.
The functional AD boundary is unchanged: traced tensors have no mutable
destination surface, and eager `_into` writes a caller-owned `Tensor` and
rejects tracked operands or active trace capture before touching storage.

## Verified Scope And Limitations

`scripts/check-api-registry-conformance.py` enforces agreement between the
`destination_policy;` registries, `docs/spec/generated/api-ops.md`, and the
compiled concrete, eager, and traced public surfaces. The `api-surface` lane
runs the checker on freshly compiled snapshots; the `ci-config` lane runs the
fixture suite and the policy/report check. Neither requires physical GPU
hardware. Run
`python3 scripts/check-api-registry-conformance.py --destination-report` to
inspect current versus target progress, including each unresolved target's
linked blocker and remaining scope.

At this revision there are 109 registered core and linalg operations: 87
implemented targets (66 core — 64 overwrite-only entries plus `matmul_into` and
`dot_general_into` with overwrite, accumulate and scaled — and 21 linalg
overwrite entries), 3 unresolved targets (`outer`, `zeros_like`, `ones_like`,
each carrying an `into_rationale` linked to `#3349`), and 19 intentional
omissions (8 view transforms, 10 non-concrete core entries and opaque
`householder_qr`). Registry targets are distinct from backend behavior. The
`#3294` capability descriptor currently covers core primitives for CPU and CUDA
only; its destination axes (`write_output`, `strided_output`, `accumulation`)
are declared-only except for the CUDA `dot_general` rows verified by `#3368`'s
admission and device tests. The table below summarizes behavior evidence from
the implementation and test suites, not a claim derived from `target_into`.

| Backend | Direct | Same-device fallback | Unsupported | Unverified / evidence |
| --- | --- | --- | --- | --- |
| CPU (`CpuEngine`) | `matmul_into`/`dot_general_into` (all three modes, compact and strided host destinations); the six core elementwise overwrite entries (`add`/`sub`/`mul`/`div`/`neg`/`conj`) through `elementwise_read_into`; 15 linalg overwrite entries on compact column-major host destinations with default options where applicable (`cholesky`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `qr`, `triangular_solve`, `lu`, `full_piv_lu`, `full_piv_lu_truncated`, `rank_revealing_qr`, `full_piv_lu_solve`, `solve`, `eig`, `eigvals`). | The other 58 core overwrite entries materialize one same-placement result and copy through `copy_read_into`; linalg `lstsq`, `det`, `slogdet`, `inv`, `pinv`, `norm` and non-default option or non-compact destination cases of direct-capable entries use the materialize-and-copy/composite routes. | Modes outside `into:` (for example `accumulate`/`scaled` on overwrite-only entries), invalid metadata, read-only or overlapping destinations, and existing dtype/rank restrictions are rejected before any write. | Verified in normal CPU CI by the runtime, CPU, linalg and eager AD suites (`tenferro-runtime/src/api/tests/*_into.rs`, `tenferro-linalg/src/api/tests/{into_entries,solution_into,destination_validation}.rs`, `tenferro-linalg/src/cpu/tests/read_into_fallbacks.rs`, `tenferro-linalg/tests/cpu_linalg_allocation/warm_into.rs`, `tenferro-cpu/tests/integration/dot_conj_destinations.rs`, `tenferro-cpu/tests/dot_into_allocations.rs`, `tenferro-ad/tests/integration/eager_elementwise_into.rs`). No CPU destination behavior is left unverified; `#3294` destination axes remain declared-only. |
| CUDA (`CudaEngine`) | `matmul_into`/`dot_general_into` write owned compact device destinations directly through cuTENSOR for `F32`/`F64`/`C32`/`C64`, including accumulate/scaled modes and conjugation flags; the six core elementwise overwrite entries use `elementwise_read_into` for owned compact destinations and the direct layout kernel or a same-device scratch for strided/offset views. | Supported linalg overwrite entries (all except complete-pivot LU and general `eig`/`eigvals`) compute into an owned same-device result and copy with `copy_read_into`; `pinv_into` stages the closing contraction temporary before copying. Other core materialize-and-copy entries use the same same-device result-and-copy route for dtypes their allocating route serves. | Contraction destinations that are host-owned, foreign, read-only, wider than the copy-ABI rank limit, or a non-contraction dtype are refused before staging or writing; complete-pivot LU (`full_piv_lu`, `full_piv_lu_truncated`, `full_piv_lu_solve`) and general `eig`/`eigvals` are `Unsupported`; unsupported dtypes/ops leave the destination untouched. | Device-free admission/refusal tests run in CPU CI (`cuda/structural/tests/dot_destination.rs`, capability tests). Device behavior is covered by the GPU lane's `seam_dot.rs`, `seam_structural`, `gpu_linalg/{destinations,solution_into}.rs` and `seam_capability.rs`. `#3368`'s CUDA device half (owned/strided writes, conjugation, zero-beta poison, batched contraction, alternating buffers, transfer counters and refusal-before-staging on hardware) remains unverified without a CUDA device and is recorded as a blocker under `#3349`/`#3368`. |
| Metal (`MetalEngine`) | None for destination writes; the capability table declares `write_output`, `strided_output` and `accumulation` `Unsupported` for every row. | The six core elementwise overwrite entries accept compact owned destinations of the same context for Metal-supported dtypes through a result-sized shared-allocation temporary copied by the CPU, with no device transfer. | Every contraction destination is refused from metadata before allocation, submission or writing for all dtypes, modes, conjugation flags and layouts; all linalg destinations are unsupported (no `LinalgBackend` implementation); other core destinations fail at the unsupported allocating entry or the default `copy_read_into` refusal. | Device-free capability/refusal tests live in `metal/capability/tests.rs` and `metal/contraction/tests.rs` (macOS profile with the `metal` feature); device behavior in `tests/metal_engine.rs` runs in the macOS profile with `TENFERRO_REQUIRE_METAL=1`. Unverified on Linux CPU workers. |
| ROCm (`RocmEngine`) | None. | None. | All core and linalg destinations are unsupported: no tensor operation dispatches to `RocmEngine`; the `rocm` features serve discovery, storage and explicit transfers only. | Skeleton/contract tests in `rocm_engine.rs` and `rocm_contract.rs`; the `rocm-device` profile runs on dispatch. Unverified without ROCm hardware. |

Limitations:

- Three target operations remain planned and linked to `#3349`:
  `outer` (overwrite, accumulate, scaled) and `zeros_like`/`ones_like`
  (overwrite). Keep `#3349` open until they and any other agreed target are
  implemented and verified.
- `#3368`'s CUDA device half is unverified without CUDA hardware; the existing
  GPU test job carries the `#[ignore = "requires CUDA"]` tests for the hardware
  run.
- Traced tensors remain strictly functional (`TracedTensor`, `TraceContext`,
  and `TracedLinalgOps` expose no `*_into`, `*_in_place`, or `Dest<...>`
  surface). Eager `EagerSession::{add,sub,mul,div,neg,conj}_into` (#2701) write
  only to a caller-owned `TensorWrite` and reject tracked operands or active
  trace capture before touching the destination.
- CPU jobs do not require a physical GPU; accelerator behavior is exercised only
  by the existing device jobs (macOS for Metal, the GPU partition for CUDA, and
  `rocm-device` on dispatch).
