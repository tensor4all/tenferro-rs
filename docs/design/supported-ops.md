# Supported Operations By Crate

This page is the implementation-facing inventory for the current workspace. It
is operational, not aspirational: unsupported families are called out
explicitly. Public user docs import the direct public crates instead of a broad
facade.

The user-facing operation **contract** — categories × surfaces and the
Eager/Traced parity rule — is specified in
[operation-categories.md](../spec/operation-categories.md). This inventory should
conform to that contract.

---

## `tenferro-tensor`

`tenferro-tensor` owns dense tensor storage, dtype dispatch, backend traits,
CPU execution, and backend-parametric concrete tensor kernels.

### Tensor Values

- `Tensor` dynamic dtype wrapper for `F32`, `F64`, `I32`, `I64`, `Bool`,
  `C32`, and `C64`. It remains dynamic-rank.
- `TypedTensor<T, R = DynRank>` typed runtime tensor payload with optional
  compile-time rank metadata.
- `TypedTensorView` and `TypedTensorViewMut` carry arbitrary strides, offsets,
  and metadata-only layout transforms.
- Owned tensors are compact column-major and may hold host buffers or
  backend-owned buffers. Compact-only boundaries may canonicalize views within
  the same placement, but they do not silently transfer between CPU and GPU.

### Backend Surface

`TensorBackend` / `Engine` currently cover:

- Elementwise: add, multiply, negate, conjugate, divide, abs, sign, maximum,
  minimum, compare, select, clamp.
- Analytic: exp, log, sin, cos, tanh, sqrt, rsqrt, pow, expm1, log1p, erf, erfc,
  xlogy (erf/erfc/xlogy are real only).
- Structural: transpose, reshape, broadcast, convert, diagonal
  extraction/embedding, triangular masks.
- Reductions: sum, product, max, min.
- Contraction: `dot_general`.
- Indexing: gather, scatter, slice, dynamic slice, pad, concatenate, reverse.
- Shape packing helpers: `tenferro_tensor::backend::stack` and
  `tenferro_tensor::backend::index_select` compose reshape/concatenate/gather
  for host-known positions.
- Placement: explicit host/device upload and download hooks.
- Optional backend elementwise fusion. CPU fusion declines regions containing
  `erf`, `erfc`, or `xlogy` (no `strided_fused` instruction); CUDA fusion emits
  `Erf` and declines `erfc`/`xlogy` (not yet supported on CUDA).

### Composite Operations

`reduce_mean` and `take_along_axis` are not primitives.
(`sigmoid`, `silu`, `softplus`, `gelu` and `gelu_tanh` were composites; they are
now core semantic ops with analytic AD rules, see
[nn-ops-speed.md](./nn-ops-speed.md#implemented-mapping). Their composite
formulations stay in `composite.rs` as the test reference. The softmax family is
the `Softmax` and `SoftmaxVjp` semantic ops in the same way, and `layer_norm` and
`rms_norm` are `NormRow`, `NormRowVjpInput` and `NormRowVjpParams`; their
composites also run on engines without a row kernel, such as CUDA.)
Each is written once in `tenferro-runtime/src/composite.rs` over a small
primitive vocabulary (`CompositeOps`) that the traced (`TracedTensor`), eager
(`EagerSession`, implemented in `tenferro-ad`) and concrete (`CoreOps`)
surfaces implement, so the
formulation, validation and edge-case policy cannot drift between surfaces or
backends; backend parity reduces to the parity of the primitives used. Index
tuples for `take_along_axis` are built on the backend from scalar constants
(an `O(log n)` doubling `iota`), so no host index data crosses a device
boundary and the traced form runs on device runtimes. New composites follow
the same pattern; a composite that later gets a fused kernel (B2 of #2010 for
the normalizations) keeps this as its specification and reference.

### CPU Status

The CPU backend is the main complete backend. It needs no provider feature:
every build links faer-backed GEMM/linalg plus cpueinsum/tcontract.

Elementwise, reductions, structural operations, indexing, `dot_general`, and
the standard linalg extension are implemented on CPU for the supported dtype
subset of each op. CPU `dot_general`, grouped GEMM, and N-ary concrete einsum
delegate to cpueinsum; CPU linalg delegates to tlinalg. There is no runtime
provider-override hook.

### CUDA/CubeCL Status

The public GPU crate exposes this backend as
`tenferro_gpu::cuda::CudaBackend` behind the `cuda` feature. It is backed
by CubeCL/CubeCL-CUDA and runtime-loaded cuTENSOR, cuSOLVER, and cuBLAS.
Static kernels live in `crates/tenferro-gpu/src/kernels`.

Implemented GPU coverage is broad. The user-facing
[`Devices and GPU`](../guides/devices-and-gpu.md) guide contains the current
CUDA operation and dtype matrix. The high-level categories are:

- explicit upload/download and device pointer bridge,
- `F32`/`F64` elementwise arithmetic, comparison, selection, clamp, and
  analytic unary operations; `I32`/`I64` add/sub/mul/div/rem, neg/abs/sign/pow,
  compare/select, and minimum/maximum; plus `C32`/`C64` add/mul/div/neg/conj
  and real-output magnitude (`abs`),
- reductions including sum/product for `F32`, `F64`, `I32`, `I64`, `C32`, and
  `C64`, and min/max for `F32`/`F64`/`I32`/`I64`,
- reshape for all public tensor dtypes, and other structural operations
  including transpose, broadcast, reverse, concatenate, diagonal
  extraction/embedding, and triangular masks for all public tensor dtypes,
- slice/pad/concatenate/reverse for all public tensor dtypes; gather for
  `F32`, `F64`, `I32`, `Bool`, `C32`, and `C64` data with numeric index
  tensors; dynamic slice for those numeric/complex and `Bool` data dtypes with
  numeric starts; additive scatter only for
  floating and complex data (not integer or `Bool` data),
- cuTENSOR-backed contraction paths for real and complex floating dtypes,
- cuSOLVER/cuBLAS linalg extension paths for real and complex floating dtypes.

Unsupported GPU operations and unsupported dtypes return `BackendFailure`.
Known CUDA backend limitations are operation-specific: `eig`,
`full_piv_lu`, `full_piv_lu_solve`, `dynamic_update_slice`, remaining integer
numeric/linalg gaps, `Bool` arithmetic/reduction/linalg and additive scatter,
and selected complex analytic or ordering operations.
`eig` is not provided by cuSOLVER and permanently returns `BackendFailure` on
CubeCL. HIP/ROCm has no implementation.

## `tenferro-internal-ops`

`tenferro-internal-ops` owns graph operations and shared primitive-rule vocabulary.

- `StdTensorOp` is the mainline operation vocabulary.
- `tenferro_ops::ad` retains builder/error/transpose-input contracts, context
  metadata, support helpers and residual declarations, not a core AD emitter.
- Core semantic AD transforms are owned by `tenferro-ad`.
- The `ExtensionOp` boundary exists for registered extension operations.
- With `default-features = false`, feature-gated builder/support APIs are not
  compiled; context metadata and `ResidualSpec` remain available.
- Non-mainline semiring/algebra graph surfaces remain transitional and should
  not be extended by new work.

## `tenferro-runtime`

`tenferro-runtime` owns operation-agnostic runtime infrastructure:

- `Runtime` for compiled graph execution across registered backend engines and
  installed extension modules,
- `ExtensionModule` and `ExtensionEngine` for backend-parametric extension
  execution hooks,
- `ExtensionExecutionContext` for passing backend and extension cache state to
  one runtime operation,
- `ExtensionCacheStore`, `ExtensionCacheKey`, and cache selectors/limits.

Applications import these runtime types directly from `tenferro-runtime`.

## `tenferro-einsum`

`tenferro-einsum` is the standard einsum extension. It owns subscript parsing,
contraction planning, graph-fragment lowering, eager concrete execution,
runtime registration, extension-owned caches, and the einsum AD rule when the
`autodiff` feature is enabled.

Implemented:

- `Subscripts::parse` and integer-label `Subscripts::new`.
- `NestedEinsum::parse` for parenthesized contraction order.
- `ContractionTree::optimize`, `optimize_with_options`, and `from_pairs`
  (planner entry points, exception E09 of the generated API page).
- `build_einsum_fragment` for traced graph lowering.
- `EinsumOps` (`[&a, &b].einsum(spec, exec)`, `einsum_with`, `einsum_into`)
  and `ConcreteEinsumPlan` for concrete execution, over the crate-private
  `eager_einsum` executor.
- `TracedEinsumOps::einsum` on `TraceContext` and
  `tenferro_einsum::extension_module` for traced runtime execution.
- Repeated-label semantics:
  - `ii->` trace,
  - `ii->i` diagonal extraction,
  - `iij->ij` higher-rank diagonal extraction,
  - `i->ii` diagonal embedding.

Strict binary lowering is an optimization only. It rejects repeated-label
patterns and lets the general path handle diagonalization.

## `tenferro-linalg`

`tenferro-linalg` is the standard linalg extension. It exposes traced linalg
functions such as `svd`, `qr`, `cholesky`, `solve`, `triangular_solve`, `lu`,
`full_piv_lu`, `eig`, `eigh`, `pinv`, `det`, `slogdet`, and `norm`, plus an
eager `EagerTensor` surface when `autodiff` is enabled.

The crate owns the linalg extension payload, direct `LinalgBackend` trait,
runtime registration, CPU linalg kernels, CUDA linalg bridge code, and linalg
AD rules where implemented. `tenferro-gpu` remains the CUDA backend and resource
owner; `tenferro-linalg` optionally depends on it for CUDA linalg execution.

## `tenferro-fft`

`tenferro-fft` is the standard FFT extension. It follows the same explicit
runtime registration model as einsum and linalg.

## Public Crates

The workspace intentionally has no root `tenferro` facade crate. Applications
import runtime APIs from `tenferro-runtime`, eager and transform AD APIs from
`tenferro-ad`, and operation families from explicit crates such as
`tenferro-einsum`, `tenferro-linalg`, and `tenferro-fft`.

Runtime surfaces can evaluate through `CpuBackend` or the CUDA backend when the
program uses operations supported by that backend and tensors are placed
explicitly by the execution pipeline or caller. Unsupported GPU ops return
errors rather than silently falling back to CPU.

## AD Support Notes

Current mainline AD coverage is intentionally narrower than primal execution.
Core primitive derivatives live in `crates/tenferro-ad/src/semantic_transform.rs`
and its helper modules; extension-specific rules live in the owning extension crate. Rules must have corresponding
oracle/finite-difference coverage before being treated as supported mainline AD.

AD feature selection is crate-specific. `tenferro-internal-ops` enables its
shared `autodiff` vocabulary/support APIs by default; operation-family crates
control their AD separately (for example, `tenferro-linalg/autodiff` is opt-in).
Backend selection is independent of retaining shared metadata contracts.
