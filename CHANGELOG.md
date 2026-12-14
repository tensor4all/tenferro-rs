# Changelog

All notable changes to the `tenferro-*` crates are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.13.0] - Unreleased

### Breaking changes

- **Consolidated backend trait owned/`_read` twins in `tenferro_tensor::backend`** (#2223):
  - Removed all 22 owned twins (`gather`, `scatter`, `slice`, `dynamic_slice`,
    `dynamic_update_slice`, `pad`, `concatenate`, `reverse`, `extract_diagonal`,
    `embed_diagonal`, `tril`, `triu`, `rem`, `dot_general_with_conj`; `add_into`,
    `sub_into`, `mul_into`, `neg_into`, `conj_into`, `div_into`; `dot_general_cached`,
    `dot_general_with_conj_cached`) plus owned `TensorStructural::cast` and
    `TensorStructural::convert`. Pass `TensorRead::from_tensor(&t)` to the single
    `*_read` hook instead.
  - Deleted `stage_view` / `StagedRead` and every staging read default. Read hooks on
    `TensorStructural` (`cast_read`, `extract_diagonal_read`, `embed_diagonal_read`,
    `tril_read`, `triu_read`) and `TensorIndexing` (`gather_read`, `scatter_read`,
    `slice_read`, `dynamic_slice_read`, `dynamic_update_slice_read`, `pad_read`,
    `concatenate_read`, `reverse_read`) are now required.
  - Moved `gather_read` from `Engine` to `TensorIndexing`.
  - `TensorElementwise::rem_read` now defaults to `Error::Unsupported` with op label
    `"rem"`; `TensorDot::dot_general_with_conj_read` defaults to non-staging
    `conj_read` + `dot_general_read`; `SessionCachedDot` read hooks default to the
    uncached read hooks; CUDA error op labels use base op names (`"rem"`,
    `"dot_general_with_conj"`).
- **`tenferro_runtime::ImmediateEventDomainDriver` is no longer `Copy` and is no longer a
  unit value** (#2840): it owns the ready token its coalesced runs share. Build it with
  `ImmediateEventDomainDriver::new()` or `Default`; it is still `Clone`.
- **The custom compiler-pass API is removed from `tenferro_runtime::program`**
  (#2689): `SemanticTransform`, `SemanticTransformContext`, `TransformIdentity`
  and `SemanticTransformError`, with their private cache. Nothing in the
  workspace called them outside tests; AD keeps its own transforms.
- **`tenferro_runtime::ad_support::ones_tensor` and
  `tenferro_runtime::composite::scalar_tensor` are removed** (#2642). Use
  `Tensor::ones(dtype, shape)` and `Tensor::full(dtype, [0_usize; 0], value)`.
  `composite::scalar_bytes` now also accepts `Bool`, and rejects an
  unrepresentable value with `InvalidArgument` from `Tensor::full`.
- **`CudaEngine::launch_completion_syncs` is removed** (#2667). It was a
  `#[doc(hidden)]` `pub fn` that only counted the per-launch stream waits the
  engine no longer performs; `CudaRuntime::stream_waits` is the counter the tests
  pin now.
- **Every semantic-program fingerprint value changes** (#2707): the identity
  moves to `v2`. Fingerprints are process-local cache keys and nothing persists
  them.

### Changed

- **`CudaRuntime::stats` now returns `Result<t4a_cuda_runtime::Stats>` and fails fast inside a
  raw scope** (#3065, #3084): `#[doc(hidden)] CudaRuntime::stats` and
  `CudaRuntime::with_raw_locked` track active raw scopes per thread and runtime so calling
  `stats()` (or re-entering `with_raw`) from inside `CudaEngine::with_raw` on the same runtime
  and thread returns `Error::RuntimeState` instead of deadlocking on the non-reentrant submission
  mutex.
- **CUDA defaults: pool release threshold at 90 % of the device, plan cache bound
  128** (#2777, from #2706). The allocation pool's default idle-memory budget is
  now 90 % of the device's total memory (it was one eighth, clamped to 4 GiB);
  `MAX_POOL_RELEASE_BYTES` (4 GiB) is gone from the default path, and an explicit
  `TENFERRO_CUDA_POOL_RELEASE_MIB` is unchanged (256 MiB floor, the device's
  memory as ceiling). `MAX_CACHED_PLANS` goes 32 → 128 on devices of 64 GiB or
  more; smaller devices keep 32. **Memory cost:** the pool's idle retention on a
  large workload is now 51–53 GiB (cuTENSOR 2.6.0) or 64.7 GiB (2.8.1) of an
  80 GiB card between runs (the budget permits up to 72 GiB), instead of at most
  4 GiB; plans add only host handles and one shared workspace. It buys 1.2 s per
  run (1.26 s of 5.04 s idle before, 0.04 s after) and zero plan evictions on a
  107-plan workload (123 at bound 32). Set `TENFERRO_CUDA_POOL_RELEASE_MIB` lower
  on a shared device.

### Added

- **Core elementwise `erfc` and `xlogy` primitives** (#2692): added `PrimitiveOpKind::Erfc` and
  `PrimitiveOpKind::Xlogy` across the op catalog, runtime IR, light kernels, `CoreOps` concrete
  surface, `TracedTensor`, and `EagerSession` for real `F32`/`F64` tensors. CPU execution uses
  vectorized `elem-simd-math` kernels on contiguous buffers with scalar fallbacks (`libm::erfc` /
  `libm::erfcf` and `xlogy(0, y) = 0` for non-NaN `y`) for strided views, scalar broadcasts, and
  non-SIMD builds; CPU elementwise fusion declines regions containing `erfc` or `xlogy`. JVP and
  VJP rules close in the core catalog (`d/dx erfc(x) = -2/sqrt(pi) * exp(-x^2)`,
  `d/da xlogy(a, b) = log(b)` via `xlogy`, and `d/db xlogy(a, b) = where(a == 0, 0, a / b)` so
  `(0, 0)` avoids NaN). CUDA/Metal and StableHLO lowering currently report both ops as unsupported.
- **Uninitialized raw CUDA session allocations: `Session::alloc_output_uninit`,
  `Session::alloc_bytes_uninit`, and `UninitOutput`** (#3065): `tenferro_gpu::cuda::raw::Session`
  now provides uninitialized counterparts to `alloc_output` and `alloc_bytes` backed by
  `t4a-cuda-runtime =0.1.2` (pinned from crates.io, replacing the temporary git rev) via
  `RawScope::alloc_uninit` / `RawScope::register_uninit` so callers that fully overwrite outputs
  avoid `cuMemsetD8Async`. `alloc_output_uninit` returns `UninitOutput<'s, T>` (exposing only raw
  pointer, shape, and byte length, with no read API); converting to an owned `TypedTensor<T>`
  requires `unsafe fn UninitOutput::assume_init(self)`, and dropping an unwritten `UninitOutput`
  releases storage through the same stream-ordered path as `alloc_output`. `alloc_bytes`,
  `alloc_output`, and `#[doc(hidden)] CudaEngine::alloc_output` are unchanged.
- **Per-dtype CUDA `SvdDriver::Auto` heuristic and explicit `SvdDriver::Fast` variant** (#3056, #3058):
  `SvdDriver::Auto` on CUDA now selects `gesvdj` for `max(m, n) <= 512` (`f64`) and `<= 64`
  (`f32`), and `gesvd` above those ceilings and for `c64`/`c32` at all sizes; `SvdDriver::Fast`
  opts into `gesvdj` up to `1536` (`f64`) and `2048` (`f32`) while keeping `Xgesvdp` explicit-only
  (with typed `BackendFailure` / `RuntimeState` limits documented).
- **Prepared CPU extension destinations** (#2746): `Runtime::prepare_extension_destination` and
  `Runtime::run_extension_into` let a registered single-output extension accumulate into
  caller-owned compact host storage. `ExecutionEngine::is_broken` lets the runtime reject
  callbacks on engines that have been marked unusable.
- **`tenferro_linalg::rocm_fft::fft`** (#2489, M5, feature `rocm`): a complex-to-complex FFT over all axes on an AMD GPU through
  rocFFT (c32, c64), on column-major host slices, runtime-loaded and selected by `gpu_provider` (an unavailable ROCm stack is an
  error, never a reroute). Tensor-free like `rocm_contract`; no `tenferro-fft` entry dispatches to it. No real, batched or
  partial-axis transforms, and no plan reuse across calls.
- **`tenferro_linalg::rocm_contract::contract`** (#2489, M4, feature `rocm`): a two-operand
  explicit-output `einsum` on an AMD GPU through rocBLAS GEMM (f32, f64, c32, c64), on column-major
  host slices, selected at run time by `gpu_provider` (an unavailable ROCm stack is an error, never
  a reroute). hipTensor is not used: on gfx1150 it terminates the process at load. The route gives
  up contraction trees and fused transfers and keeps one `dot_general` path. It is tensor-free
  because the ROCm tensor engine (M1/M2) does not exist yet; no `tenferro-einsum` entry dispatches
  to it.
- **`tenferro-linalg` feature `rocm` and `tenferro_linalg::gpu_provider`** (#2489, M3): the
  runtime-loaded ROCm provider of `tlinalg-gpu` (no ROCm library is linked at build time) and a
  run-time vendor query, `select(&dyn Probe, Request) -> Selection`, that says which of the built
  `cuda` / `rocm` providers is available on this machine and why a vendor was or was not chosen.
  `cuda` and `rocm` are additive; a request for one vendor is never rerouted to the other. There is
  no ROCm engine yet (`tenferro-gpu` has no `rocm` feature), so no operation dispatches to ROCm.
- **`full_piv_lu_truncated` / `full_piv_lu_truncated_with`: rank-truncated complete-pivot
  LU on the concrete layer** (#2488 step 2). `FullPivLuTruncation { max_rank, abs_tol,
  rel_tol }` stops the factorization early and `FullPivLuTruncated { p, l, u, q, parity,
  rank }` reports the accepted pivots per batch item; `L`/`U` have the capacity
  `min(m, n, max_rank)` and zeros past the rank. It reaches the `tlinalg 0.13`
  truncating kernel; no LU is written in tenferro. With default options the factors are
  bitwise those of `full_piv_lu`. Existing routes (`lu`, `full_piv_lu`) and their
  defaults are unchanged. No traced or eager form, no derivative, CUDA `Unsupported`.
- **Sampled einsum: `SampledEinsumPlan` and `einsum_at` (#2675).** A
  contraction evaluated only at a list of output configurations,
  `Y[rest..., s] = T[rest..., c_s]`, without forming `T`: each tree node keeps
  one row per distinct partial configuration (sparse-state contraction, ported
  from Feng Pan's prototype Fanerst/sampled-einsum). `Samples` names the
  sampled output labels and their values (duplicates allowed); `SampleOptions`
  carries the contraction order (`EinsumOptions`), the chunk cap and the
  full-product threshold. The plan follows the given order exactly and its
  `report()` gives every node's `|P_v|`, per-step kind and flops, and the
  planned peak of live temporaries, which execution measures equal. Concrete
  (any engine) and eager (`execute_eager`, `EagerEinsumOps::einsum_at`), whose
  gradients are those of a function of the sampled outputs, not of the full
  contraction. Gathered-pair steps run through the chunk loop of the sliced
  einsum, now shared (`crate::chunked`). Traced and the gather-free v1 are
  not in this step.
- **Sliced einsum: `SlicedEinsumPlan` with a memory target (#2676).** Opt-in
  plan in `tenferro-einsum`: `SliceOptions` takes a target (log2 elements of
  the largest intermediate of one slice) and/or labels to slice. Planning runs
  omeco's slicer when the tree misses the target, keeps an explicit order, and
  fails with the new `Error::MemoryTargetUnmet` before execution when the
  target cannot be met. `execute`, `execute_into` and `execute_range_into` run
  one prepared tree per slice into an accumulator; `report()` gives the sliced
  labels, slice count, per-slice largest and peak intermediate, and flops
  against the unsliced tree. Existing einsum calls are unchanged. CPU/concrete
  only in this step; only contracted labels are sliced.

- **`GraphCompiler::compile_with_inputs(outputs, inputs)` (#2642).** One entry
  point for any number of outputs and a fixed input order: the listed
  placeholders come first, in the given order, then the remaining live inputs in
  context order. It takes no dtype or shape: a placeholder keeps the declaration
  it was traced with. `compile`, `compile_many` and `compile_with_input_specs`
  stay; the guides now use `compile_with_inputs`.

- **`cbrng`, the reference for random numbers (#2714, step 1).**
  A new dependency-free crate (introduced as `tenferro-random-core` and renamed
  to `cbrng` before release, #2733) with the `CounterRng` trait, the
  `philox4x32-10` (default) and `threefry2x32-20` algorithms, key seed, split
  and fold-in, and the per-element sample transforms (raw bits, uniform,
  uniform range, complex uniform, Box–Muller normal and complex normal,
  integers by 64-bit multiply) with its own `log` and `sincospi`, so samples are
  bit-identical across backends. No random tensor operation uses it yet.
- **Filled constants on every layer (#2642).** `zeros(dtype, shape)`,
  `ones(dtype, shape)` and `full(dtype, shape, value)` on `Tensor`,
  `TraceContext` and `EagerSession`. The traced form is a rank-0 graph constant
  broadcast to `shape`; the eager form uploads one element and returns an
  untracked broadcast view. `value` is an `f64`, accepted by an integer dtype only
  when exact and in range and by `Bool` only when `0` or `1`.

- Recorded sub-programs, the first slice of #2691: `TraceContext::record`
  traces a closure once over symbolic-extent parameters and returns a
  `RecordedProgram`, which holds a closed, shape-generic
  `tenferro_runtime::program::Subprogram` and the tensors the closure captured.
  Tensors bound from data (`from_vec_col_major`, `from_tensor_concrete_shape`)
  are captures, hoisted to trailing inputs, so two recordings of one closure
  compare equal (`Eq`/`Hash`, and `Subprogram::semantic_fingerprint`, which
  includes the parameter/capture split) whatever data they captured. Values
  from constant constructors (`full`, `zeros`, `scalar`, ...) stay `Constant`
  ops and are part of the identity. The semantic-program fingerprint moves to
  `v2`, which also encodes the sub-program calls an operation carries. Every
  fingerprint value changes, including where `Debug` prints one; fingerprints
  are process-local cache keys and nothing persists them. Operations that carry and run sub-programs follow in the
  next step; see `docs/design/subprograms.md`.

- **Reusable overwrite destinations for FFTs (#2665).** All eight concrete `_into`
  methods and `FftExecutor` write a caller-owned destination; shape, dtype,
  placement, allocation domain and layout are checked before execution. Warmed
  calls make no Rust heap allocation for C2C, R2C and C2R in `f32` and `f64`.
  The eager and traced APIs are unchanged.

- **`FftExecutor`'s allocating transforms take any `AsView` input (#2687).**
  `fft_with`, `ifft_with`, `rfft_with`, `irfft_with`, `fftn_with`, `ifftn_with`,
  `rfftn_with` and `irfftn_with` now take `&X` for `X: AsView + ?Sized`, the same
  input as their `_into` twins, so a typed tensor, a compact borrowed read or a
  supported strided view uses the executor's plan cache without being copied into
  an owned `Tensor` first. An owned-`Tensor` call is unchanged. A borrowed view
  that is not compact column-major is staged once into compact storage, as the
  `_into` forms do.

### Fixed

- **A sampled einsum's gathered-pairs step runs on a device engine (#2808,
  Refs #2675).** On CUDA the step failed once its result had more than 8 modes
  (`destination view rank 22 is not served`: the dot's scratch-to-view copy ABI
  takes a destination view of at most 8 modes), and failed on the host-side
  accumulate whenever a chunk's contraction was not a plain batched dot. On a
  device engine each chunk is now contracted by the allocating run and copied
  into its window on a rank-3 view `[prefix, rows, suffix]` of the step result,
  so no destination view above rank 3 reaches the dot. CPU engines are unchanged.

### Changed

- **CUDA `vdot_read` is one cuBLAS conjugate dot** (#2624). The operation no
  longer composes `conj_read` -> `mul_read` -> `reduce_axes`, which copied the
  left operand for a conjugation that is the identity on a real dtype, wrote a
  full product tensor and launched a separate reduction: it is one
  `cublasDdot`/`cublasSdot` on the real widths and one
  `cublasZdotc`/`cublasCdotc` on the complex ones, over the operands' compact
  spans, writing the rank-0 result on the engine's stream. Semantics, layouts,
  empty and rank-0 operands and aliasing are unchanged; a strided or offset view
  keeps the staging copy it already took. The length travels as cuBLAS's 32-bit
  argument, so a dot of more than `i32::MAX` elements is now refused with a typed
  `Unsupported` error instead of being folded in two passes.

- **A CUDA launch no longer drains the stream** (#2667). Work is observed at the
  host's own barrier (a download waits for its own copy; `synchronize` is the
  explicit one), as `docs/guides/devices-and-gpu.md` already documented. No
  numerics change; the same kernels run in the same order. The one removed
  public item is listed under Breaking changes.

### Fixed

- **`full` accepts every exactly representable integer and checks its shape first**
  (#2698). `Tensor::full(DType::I64, ..)` rejected values of magnitude `9.0e15` and
  above although they are exact in binary64; it now decides against
  `-(2^63) <= value < 2^63`. Eager and traced `full` validate the shape product
  before allocating or recording, so every surface reports the same typed
  `InvalidArgument { argument: "shape" }` instead of a wrapped overflow.
- **Concrete `cast` and `convert` read their operand once** (#2699). The bodies no
  longer choose between the owned and the read engine entry. The registry
  `layout:` text and the shipped skill cheatsheet claimed that every non-owned
  receiver is gathered first; that was false (the CPU engine reads a strided or
  offset view in place, CUDA gathers once into one flat-span `Convert`, and a
  backend without a view-capable route returns an error). The text is corrected,
  including the 0.12.0 line above.
- **Metal checks element counts and byte lengths before allocating or launching**
  (#2669, #2672). `MetalEngine::len`, `RuntimeCell::wrap` and
  `MetalContext::element_bytes` used a wrapping product or a saturating byte
  length; overflow is now `Error::RuntimeState`.

### Dependency moves

The workspace moves onto the strided 0.18 train and `threadteam` 0.6; faer is
consumed as `colmat` from 0.34 on (it was `t4a-faer` up to 0.33).
`scripts/check-stack-versions.py` and its test expect this train, so the publish
preflight (`scripts/release-publish.py`) no longer stops on the old 0.15/0.7/0.8
strided pins.

| dependency | 0.12.0 | 0.13.0 |
|---|---|---|
| `threadteam` | 0.5.1 | 0.6.0 |
| `strided-basic`, `-perm`, `-kernel`, `-fused`, `-nn` | 0.12.0 | 0.18.0 |
| `strided-view`, `strided-traits` | 0.7.1 / 0.7.0 | 0.18.0 |
| `t4a-faer` / `colmat` | `t4a-faer` 0.33.0 | `colmat` 0.34.0 |
| `tcontract-exec` | 0.12.0 | 0.15.0 |
| `tlinalg` | 0.11.0 | 0.14.0 |
| `cpueinsum` | 0.12.0 | 0.16.0 |
| `t4a-cuda-kernels` | `=0.3.0` | `=0.4.0` |
| `tlinalg-gpu`, `tidu` | not used | `=0.1.1`, 0.3.0 |

`t4a-cuda-runtime` stays the `=0.1.1` git pin (rev `147af9e`); the version is on
crates.io and the pin passes `check-git-pin-content.py`.

### Internal

- The checked-in `api/*.txt` snapshots are gone; the registry conformance check
  on the generated surface is the verdict (#2664).
- Creusot contracts for the contiguous mutable split in `tenferro-tensor`
  (#2690, #2709); they compile only under `cfg(creusot)`.
- README leads with the rationale and links `tenferro-examples` (#2681); shipped
  examples bind and reuse one CPU engine (#2680).

## [0.12.0] - 2026-11-19

### Breaking changes — one call grammar (#2552, ships in 0.12.0)

Every operation family (core, linalg, einsum, FFT) now has one spelling per
layer, generated from a per-family registry. The operation list, options,
`_into` modes, layout behaviour and declared omissions are in
`docs/spec/generated/api-ops.md`; the migration table is in
`docs/getting-started/api-migration.md`.

- **The grammar.** Concrete: `x.op(…, exec)`, `x.op_with(…, &opts, exec)` and,
  where declared, `x.op_into(…, &opts, exec, dest)`; the engine is always the
  last argument. Traced: `t.op(…)` / `t.op_with(…, &opts)`. Eager: the
  `EagerSession` is the receiver, `sess.op(&x, …)` / `sess.op_with(&x, …, &opts)`.
  A concrete receiver is any `AsView` (`Tensor`, `TensorRead`, `TypedTensor<T>`,
  `TypedTensorView<T>`, and references to them): owned, borrowed, typed and
  strided inputs call the same method, and typed inputs return typed results.
  Options are `#[non_exhaustive]` structs built with setters
  (`SvdOptions::default().shape(SvdShape::Full)`).
  An operation has an `XxxOptions` type and an `op_with` form only when it has
  semantic options: `add`, `solve`, `lstsq`, `householder_qr`, `lu`,
  `full_piv_lu`, `full_piv_lu_solve`, `eig`, `eigvals`, `slogdet`, `det`, `inv`
  and `tensordot` have none, so their `_into` forms (`solve_into`, `add_into`)
  take no options either (#2552 Q14).
- **New traits.** `CoreOps` (tenferro-runtime), `LinalgOps`, `TracedLinalgOps`,
  `EagerLinalgOps`, `EinsumOps` (on `[X]` / `[X; N]`), `TensordotOps`,
  `TracedEinsumOps` (on `TraceContext`), `TracedTensordotOps`, `EagerEinsumOps`,
  `FftOps`, `TracedFftOps`, `EagerFftOps`. Core traced and eager operations
  stay inherent `TracedTensor` / `EagerSession` methods.
- **Removed traits.** `TensorLinalgExt`, `TensorReadLinalgExt`,
  `TypedTensorLinalgExt`, `TracedTensorLinalgExt`, `TraceContextLinalgExt`,
  `EagerSessionLinalgExt`, `EagerTensorLinalgExt`; `TensorEinsumExt`,
  `TensorEinsumIntoExt`, `TensorReadEinsumExt`, `TensorReadEinsumIntoExt`,
  `TypedTensorEinsumExt`, `TypedTensorEinsumIntoExt`,
  `TypedTensorReadEinsumExt`, `TypedTensorReadEinsumIntoExt`,
  `TensorTensordotExt`, `TypedTensorTensordotExt`, `TraceContextEinsumExt`,
  `TracedTensorEinsumExt`, `EagerSessionEinsumExt`; `TensorFftExt`,
  `TensorReadFftExt`, `TracedTensorFftExt`, `TraceContextFftExt`,
  `EagerSessionFftExt`, `EagerTensorFftExt`; `TensorSessionOpsExt`,
  `TypedTensorSessionOpsExt`, `TypedTensorMaskSessionOpsExt`.
- **Removed spellings.** Every `*_read` operation (`svd_read`,
  `einsum_read_into`, `fft_read`, …: pass the `TensorRead` to the plain
  method), `svd_full` (`svd_with` + `SvdShape::Full`), `*_with_options`
  (`*_with`), `pinv_with_rtol` (`PinvOptions::rtol`), `solve_read_into`
  (`solve_into` with `Dest::overwrite`), positional `triangular_solve` and
  `norm` arguments (`TriangularSolveOptions`, `NormOptions`),
  `einsum_notation` / `einsum_subscripts` (`einsum` takes any `EinsumSpec`),
  `ConcreteEinsumPlan::prepare_{subscripts,notation,typed*,read*}` and
  `execute_{typed,read}*` / `execute_read_into_accum`
  (`prepare(inputs, spec, &opts)`, `execute`, `execute_into(.., dest)`),
  `dot_general_with_conj` (`dot_general_with` +
  `DotGeneralOptions::default().lhs(Conj::Yes)`), the positional
  `FftExecutor::{fft, ifft, rfft, irfft, fftn, ifftn, rfftn, irfftn}`
  (`FftExecutor::*_with(&x, &opts, exec)`), the typed
  `add_into(&rhs, &mut out, exec)` (`add_into(&rhs, &opts, exec, dest)`), and
  the six free functions `svd_with_exec`, `svd_values_with_exec`,
  `qr_with_exec`, `eigh_with_exec`, `eigh_values_with_exec`,
  `eig_values_with_exec`. Backend and provider hooks (`*_read`,
  `*_read_into_accum` on `Engine`, `TensorDot`, `LinalgBackend`, `FftBackend`,
  and `LinalgBackend::svd_full`) are provider contracts and are unchanged.
- **Results are structs.** `Svd { u, s, vh }`, `Qr { q, r }`,
  `Lu { p, l, u, parity }`, `FullPivLu { p, l, u, q, parity }`,
  `Eig { values, vectors }`, `Eigh { values, vectors }` and
  `Slogdet { sign, log_abs_det }` replace the tuples and the aliases
  `TypedSvd`, `TypedLu`, `TypedFullPivLu`, `TypedEig` and
  `TypedRankRevealingQrResult`; fields keep the former tuple order.
- **Destinations.** `_into` writes into a `tenferro_tensor::Dest`
  (`Dest::overwrite`, `Dest::accumulate`, `Dest::scaled(out, alpha, beta)`) and
  exists only where the registry declares it: `add_into` and `solve_into`
  (overwrite), `einsum_into` and `ConcreteEinsumPlan::execute_into` (overwrite,
  accumulate, scaled). An undeclared mode is `Unsupported` before any write.
- **Signed axes.** Public axis arguments of `CoreOps`, `TracedTensor`,
  `EagerSession`, linalg `norm`, FFT options and `TensorDotAxes::Axes` are
  `isize`; a negative axis counts from the end. `AxisVec`, `normalize_axis`
  and `normalize_axes` are public, and `AxisOutOfBounds.axis` is `isize`.
  IR-shaped configurations (`DotGeneralConfig`, `GatherConfig`) and the
  dimension map of `broadcast_in_dim` keep `usize`.
- **Lanes.** `CpuEngine::with_lanes(&shares, &mut pools, |i, lane| ..)` splits
  the engine's thread budget into lanes, each with a caller-owned
  `BufferPool` (now re-exported at the `tenferro-cpu` root), and replaces the
  `*_with_exec` entries: inside a lane the ordinary grammar runs
  (`view.svd(lane)`). Only `svd`, `svdvals`, `qr`, `eigh`, `eigvalsh` and
  `eigvals` run in a lane; every other operation returns `Unsupported`.
- **New operations.** Concrete and eager `fftn`, `ifftn`, `rfftn`, `irfftn`;
  `EagerFftOps::{fft_in_place, ifft_in_place}` replace the eager-tensor
  in-place FFT (`sess.fft_in_place(x, &opts)`).
- **Behaviour changes.**
  - linalg: the typed complex `lu` / `full_piv_lu` now succeed (their `parity`
    has the input dtype); the `norm` duplicate-axis error names the role
    `"axes"` instead of `"dim"`.
  - einsum: concrete einsum and plan errors are `tenferro_tensor::Error`
    (einsum-domain errors are `Extension` with the einsum error as source);
    traced and eager errors are `tenferro_runtime::Error`, and a traced input
    from another `TraceContext` is a `Validation` error; the `_into` error
    label is `einsum_into`; a backend returning the wrong dtype for a typed
    plan result is `Error::Internal`.
  - FFT: concrete error labels are the operation name (`fft`, not
    `TensorFftExt::fft`), executor labels are `FftExecutor::fft_with` etc.;
    `ifft_in_place` validation errors name `ifft_in_place`; `FftnOptions` with
    empty `axes` transforms every axis (NumPy) instead of failing.
  - core: concrete reductions, `transpose` and `reverse` reject a repeated
    axis as `DuplicateAxis { role: "axes" }` before the engine; a typed
    `where_select` whose branch has another dtype reports `Error::Internal`;
    `convert` / `cast` accept any receiver and read it through the engine's read entry
    (a strided view is not staged first; see #2699 under 0.13.0, which corrects the
    wording this release shipped with).

### Added

- **`TensorStructural::cast_read` and `convert_read` (#2223).** The read form of the
  explicit dtype projection consumes a `TensorRead` where it lies, so a borrowed view
  is not staged before a cast. `convert_read` is the checked form (promotion-lattice
  validation, then `cast_read`). The CPU engine reads a view's own layout, including
  its float-to-int range check, which now walks the view's logical elements rather than
  its backing buffer; the CUDA engine takes one counted staging copy until a
  layout-taking `Convert` entry exists. The traced `Convert`, the eager executor, the
  eager promotion path and the erased core body now pass the operand's `TensorRead`
  through: a metadata view folds into `Convert`, and a traced convert of a program-input
  view pays no `to_contiguous_read` staging. `cast_read` carries a temporary staging
  default; it becomes required when the owned `cast`/`convert` twins are removed.

- **`CpuEngine::dispatch_costs` is public** (#2590). The read-only accessor
  returns the `threadteam::DispatchCosts` the engine's tokens use, so a caller
  can decide with `num_threads` and threadteam's `width_for_by` / `pays_at`
  whether an operation would fork before it takes a token with `exec`.
- **`CpuEngine::with_guard`, a guarded serial scope without a token** (#2591).
  It is `with_exec` at width one minus the placement token: the same refusal
  of a broken engine, the same unwind handling (a panic marks the engine
  broken) and the same workspace retention bound, but it reserves no worker.
  The body gets a `SerialCtx` with the engine's workspace and batch policy,
  which is not a provider bundle and cannot fork.
- **AD through the real FFTs (#2644).** `rfft`, `irfft`, `rfftn`, `irfftn` and
  `fft`/`fftn` of a real input now have JVP and VJP rules on the traced and
  eager paths, so an `rfft` -> spectral multiply -> `irfft` model trains
  without a complex-to-complex workaround. The VJP of `rfft` zero-pads the
  half-spectrum cotangent to the full length, applies the adjoint inverse
  transform and keeps the real part; the VJP of `irfft` is the forward
  half-spectrum transform of the cotangent with every bin except DC and (even
  length) Nyquist doubled. `n`/`shape`, every `FftNorm`, and even and odd
  lengths are covered; the complex-to-complex rules are unchanged. These
  transforms previously returned an unsupported-AD-rule error.

### Changed

- **Extension crates take the AD and CUDA capabilities from the public crates**
  (#2694). `tenferro-ad` declares an `autodiff` feature — the AD vocabulary its
  `tenferro-internal-ops` dependency already enables, now also a public name an
  extension can forward — and its `cuda` feature forwards
  `tenferro-internal-ops/cuda`. `tenferro-einsum`, `tenferro-fft`,
  `tenferro-linalg`, `ext/sparse` and `ext/tropical` declare
  `autodiff = ["tenferro-ad/autodiff"]` instead of
  `tenferro-internal-ops/autodiff`, and the CUDA families drop their inert
  `tenferro-internal-ops/cuda` forward. What is compiled is unchanged: no
  extension gains or loses a code gate, and each crate's declared feature list
  and its resolved `cargo tree -e features` output are unchanged.

- **`CpuEngine`'s engine-wide cache controls cover its extension cache store**
  (#2587). `runtime_cache_stats` adds the store's entries and retained bytes to
  `entries` and `retained_bytes`; `hits`, `misses` and `evictions` stay the plan
  cache's, and the store reports its own through `ExtensionCacheStore::stats`.
  `clear_runtime_caches` also clears the store. `ExecutionEngine::take_extension_caches`
  on `CpuEngine` and `CudaEngine` now moves the store out instead of building an
  empty placeholder store, so a take/restore round trip no longer allocates.

- **CUDA softplus is one fused launch** (#2530). `CudaEngine` now implements
  `Engine::fused_activation_read` for `softplus` on `F32`/`F64`, so concrete
  `Tensor::softplus` / `TypedTensor::softplus` and untracked eager softplus no
  longer run the multi-launch composite. The region computes the same `-|x|`,
  `exp`, `log1p` and `x + tail` through the same device helpers as the composite's
  kernels, and its closing `max` picks the operand the composite's
  compare-and-select picks, so a non-NaN input gives the composite's bits (checked
  against the composite on signed zeros, finite extremes, the smallest normal and
  subnormal magnitudes, inputs whose tail is a nonzero subnormal, `±inf` and a
  multi-block ramp). A NaN input stays NaN, possibly with a different sign or
  payload.

### Removed

- **The vendor BLAS/LAPACK CPU providers are gone, and with them the CPU backend
  feature** (#2608). Every build now links one faer-backed
  `tlinalg`/`cpueinsum`/`tcontract` stack; there is no `native`/`blas` choice, no
  `blas-openblas`/`blas-mkl`/`blas-accelerate` provider, and no
  `provider-inject`/`provider-src` test seam. Consequences for a dependent
  crate:
  - The features `native`, `blas`, `blas-openblas`, `blas-accelerate`,
    `blas-mkl`, `provider-inject`, `provider-src`, `cpueinsum-blas` and
    `tlinalg-blas` no longer exist on `tenferro-cpu`, `tenferro-linalg`,
    `tenferro-runtime`, `tenferro-ad`, `tenferro-einsum`, `tenferro-fft`,
    `tenferro-gpu`, `tenferro-xla` or `docs/tutorial-code`. A stale dependency
    line fails with "feature does not exist"; delete the feature and the
    `default-features = false` that went with it. There is no back-compat alias.
  - `tenferro-cpu` and `tenferro-runtime` no longer declare a `default` feature,
    because `default` *was* the provider selector. `tenferro-runtime` declares no
    features at all. `tenferro-cpu` keeps only `ledger` and `route-report`: test
    and host-check hooks, off by default, whose items are `#[doc(hidden)]` and
    change no numerical path.
  - The provider crates `cblas-sys`, `cblas-inject`, `blas-src`,
    `lapack`, `lapack-src` and `lapack-inject` are no longer workspace
    dependencies, so `Cargo.lock` no longer contains `openblas-src`,
    `openblas-build`, `intel-mkl-src` or `accelerate-src`.
  - `scripts/api-snapshot.sh` renamed its docs.rs snapshots from
    `+native-cuda` to `+cuda` and dropped `native` from the feature lists;
    `api/README.md` documents the new combination table.
  - CI lost the `workspace-blas` and `blas-inject` profiles and the
    `cargo test (blas inject)` context; the macOS lane is now the `macos`
    profile and no longer selects Accelerate.

- **`TensorBackendCapability::require_capability` is gone** (#2477). The
  capability descriptor is a declaration, not a gate: no production path called
  the method, and every backend already refuses a pair it cannot serve in its own
  dispatch, each spelt in its own layer (`ErrorKind::Unsupported` on CPU, plus
  `Validation(DTypeMismatch)` where an arm checks dtypes first; on CUDA the
  kernel's refusal wrapped as `RuntimeStateSource`). Use `capability()` /
  `capability_entry()` to read a declaration and let the engine refuse
  execution; `capability_output_dtype()` is unchanged.
- **Eight unused internal `pub` items are gone** (#2546): the seven in the U02
  table, plus the `transpose_primal_outputs` getter, which the table did not list
  and which with its setter gone could only return `None`. `ShapeGuardContext`
  no longer has `refresh_global_metadata`, `with_extension_ad_dispatcher`,
  `set_transpose_primal_outputs`, `transpose_primal_outputs`,
  `transpose_primal_outputs_were_used`, `take_deferred_shape_error` or
  `extend_metadata`, and `CudaEngine` no longer has `runtime_mut`. #2417 P2 landed
  without using them and nothing else in the workspace referenced them, so the
  state that only fed them went with them: the deferred shape-error side channel
  on `ShapeGuardFailure`, the extension-dispatch slot and the transpose
  primal-output keys.

### Fixed

- **AD differentiates through an FFT that is not the last operation** (#2647,
  #2648). `SemanticProgramBuilder::resolved_extent` now evaluates an
  extent that names no input, so a core `slice` VJP after `rfft` no longer
  rejects an extent such as `n / 2 + 1`. The adjoint FFT length restore now
  truncates a zero-padded tail with a static slice that publishes the input
  extent, so `grad` through `mul -> fft(n > extent)` builds and matches finite
  differences instead of failing the upstream `mul` VJP with a `ShapeMismatch`
  on `max(n, extent)`. The `rfft` analogue and multi-axis `fftn` restores are
  covered by the same change.
- **`Runtime::prepare` no longer blows up on deep reverse-mode graphs**
(#2643). The compiler's analysis shape stream combined a constant extent
baked in by the AD transform with an input-derived one into a `Max` at every
broadcast, and the tree roughly doubled per sequential op: a 10-step unrolled
RK4 `value_and_grad` graph never finished preparing and three steps were
OOM-killed at 20 GB. Nested `Max` operands are now flattened, deduplicated and
their constants folded, so that graph prepares in milliseconds.
- **Duplicate-axis validation reports one payload on the concrete, eager and
traced surfaces.** The same repeated axis in a reduction, `reverse` or
`transpose` argument reached a different validator on each layer, so
`ValidationError::DuplicateAxis` carried `role: "axes"` (concrete), `"axis"`
(eager reductions and eager/traced `reverse`), `"reduction"` (traced
reductions) or `"permutation"` (eager/traced `transpose`). Reduction and
`reverse` lists now report `"axes"` everywhere and permutations report
`"permutation"` everywhere, so a repeated axis is reported identically on the
three surfaces. The three surfaces also validate in one order — range, then
length, then duplicate — instead of the concrete layer reporting a repeat that
appears before a later out-of-range entry, and `reduce_mean` now reports an
invalid axis list before the unsupported-dtype error its composite path raises.
On the concrete surface `transpose` additionally reports
`InvalidPermutationLength` instead of `RankMismatch` for a wrong-length `perm`,
matching the other two layers. Verified by
`crates/tenferro-ad/tests/integration/duplicate_axis_payload_parity.rs`, which
compares the full payload across the three surfaces. #2601

- **A one-input `stack` / `concatenate` compiles.** The output dtype of
`StdTensorOp::Concatenate` was read from inputs 0 and 1 even though the op takes
any number of inputs, so `TracedTensor::stack(&[&x], axis)` and
`TracedTensor::concatenate(&[&x], axis)` failed in shape inference with
`missing input dtype at index 1`, and with three or more inputs the dtypes past
the second were ignored. The dtype now folds over every input. #2599

- **`EinsumOptimize::False` contracts left to right again.** The plan resolved
the `(0, 1)`-repeated JAX path through a resolver that appends a result to the
end of the operand list instead of keeping it at the front, so from four
operands on it contracted pairs of untouched inputs — `(0, 1)`, `(2, 3)`,
`(4, 5)`, ... — and built an intermediate that the notation never mentions. On
`"ij,jk,kl,lm,m->i"` (d=256, f64, serial engine) step 3 was a 256³ outer
product, 128 MiB of intermediate, and the call took 186.9 ms instead of the
3.33 ms the documented order costs (`"ij,jk,kl,lm,mn,no,o->i"`: 78.5 ms →
5.52 ms). `EinsumPlanSpec::LeftToRight` now builds the fold directly; the
`False` policy, its plan-cache identity and the extension payload are unchanged,
and `EinsumOptimize::Path` keeps its documented append-at-end semantics. Results
are bitwise identical to the same order written as an explicit `Path`, and can
differ from a previous release in the last bits because the summation order
changed.

## [0.11.0] - 2026-11-09

0.10.0 stopped identifying one body of content: the crates on crates.io were
built from `fd5fc73de6`, and `main` kept the `0.10.0` version string for the 49
commits that followed. This release renumbers that tree and collects what it
changes. The version number moves one minor, because no compatibility promise
exists yet; a Rust caller should still read it as a breaking release.

### Breaking changes

What is gone, and what moved:

- **`TypedTensor::set_placement` is fallible and only on the `Dynamic`
  representation** (#2484, merged as #2497 and #2507). It returns
  `crate::Result<()>` instead of `()`, and it and `TypedTensor::set_cpu_affinity`
  left `impl<T, R, D: Representation> TypedTensor<T, R, D>`, so a `Host`- or
  `Gpu`-typed owner can no longer be relabelled. `is_host_memory()` is the one
  host/device predicate the rest of the crate now asks.
- **`TensorRead::tensor_view`, `TensorValue::tensor_view` and
  `TensorValue::tensor_read` return `Option`** (#2486, merged as #2490). They
  answer `None` instead of aborting: `tensor_view` for any `Tensor::external`
  payload, and `tensor_read` only when the view layout differs from the stored
  tensor's (`as_tensor` compares layouts, not compactness: a reshaped external
  value that still covers the whole buffer in a different layout has no read).
- **`tenferro_runtime::dim_expr_to_sym_dim_public` is removed** (#2443, merged
  as #2473). A program input position has no meaning as a `SymDim`.
- **`SvdDriver::{Gesvdj, Gesvd, Xgesvdp}` became
  `SvdDriver::{Jacobi, QrBased, Polar}`, and `EighDriver::{Syevd, Syevj}` became
  `EighDriver::{DivideAndConquer, Jacobi}`** (#2516, merged as #2517), naming an
  algorithm family rather than a cuSOLVER routine.
- **The `rocm` placeholder feature is gone** from `tenferro-gpu` and the five
  crates that forwarded it (#2310, merged as #2470).
- **`TensorView<'a>` and `TensorViewMut<'a>` gained a defaulted
  representation parameter** (`D: Representation = Dynamic`). A type annotation
  still names the same type, but the `Host` specialization adds its own inherent
  `dtype`, so an associated-function reference such as `TensorView::dtype` is now
  `E0034` ambiguous; name the representation (`TensorView::<Dynamic>::dtype`).
- **Two generations cross the crate boundary** (see [Dependency
  moves](#dependency-moves)): `threadteam` 0.4.0 became 0.5.1 and `t4a-faer`
  0.30.0 became 0.33.0, so the `Exec`, `Par` and `TeamExec` a host builds no
  longer meet the ones this crate expects, and `tcontract-exec`/`cpueinsum`
  moved 0.10 → 0.12, so `CpuBatchPolicy`, `CpuBatchStrategy` and
  `CpuBatchThresholds` (re-exports of `tcontract_exec` types) do too. Two
  copies in one graph are `E0308`.

Nothing was removed from the linalg factorization surface itself (#2483, merged
as #2481, #2506 and #2508): that change is additive. It adds
`tenferro_tensor::capability_entry`, makes `tenferro_linalg::error::map_error`
public, and adds the six borrowed-`Exec` `*_with_exec` entries while the engine
entries keep their signatures and now run the same typed bodies.

### Dependency moves

#2494 moved the workspace onto the `threadteam` 0.5 line; #2521 moved it onto the
`t4a-faer` 0.33 chain, which is one release train because `tcontract-exec`,
`cpueinsum` and `tlinalg` all pin `t4a-faer` themselves.

| dependency | 0.10.0 | 0.11.0 |
|---|---|---|
| `threadteam` | 0.4.0 | 0.5.1 |
| `strided-basic`, `-perm`, `-kernel`, `-fused`, `-nn` | 0.11.0 | 0.12.0 |
| `strided-view` | 0.7.0 | 0.7.1 |
| `t4a-faer` | 0.30.0 | 0.33.0 |
| `tcontract-exec` | 0.10.0 | 0.12.0 |
| `tlinalg` | 0.9.0 | 0.11.0 |
| `cpueinsum`, `cpueinsum-blas` | 0.10.0 | 0.12.0 |
| `t4a-cuda-kernels` | `=0.1.1` (rev `b429d41`) | `=0.1.2` (rev `ab7395c`) |

`strided-traits` (0.7.0), `tlinalg-blas` (0.5.1) and `t4a-cuda-runtime` (0.1.0)
are unchanged. `scripts/check-single-versions.sh` is the check that keeps one
identity per crate in the resolved graph.

### Results that can differ in the final bit

Two of these changes pick a different algorithm, so the same call can return
different last bits than it did on 0.10.0. Neither is pinned by a bit-equality
test.

- **A serial `native` c64 contraction takes faer on every host class again**
  (#2524, merged as #2526). 0.10.0 had narrowed 0.9.0's rule to
  `(X86_64Avx2, 1)`, which left every other `HostClass` on `tcontract`'s packed
  driver at a thread budget of one above `m*n*k = 1 << 17`, with no measurement
  behind the exception. A budget of one now lifts the c64 bound on all six
  classes, and the test reaches the list through an exhaustive `match`. The two
  drivers do not accumulate in the same order; the test asserts which driver is
  selected and the performance note beside it cites a normwise bound, not bit
  equality.
- **`t4a-cuda-kernels` 0.1.2 changes reduction numerics** (#2534). Split pass 1
  now assigns lanes by group instead of per lane, so `sum` and `sum_squares`
  over a contiguous axis accumulate `f32`/`f64` partials in a different order
  and the result can differ in the final bit from 0.1.1. The NaN-propagating
  extrema are rewritten as selects, a near-overflow fold (`x0=x1=A`,
  `x32=x33=-A`, `A = 2^127`) that returned 0 now returns NaN, and the kernel
  ABI revision moves from 12 to 13 (no symbol, signature, struct or
  launch-geometry change).

### Added

- **`TraceContextLinalgExt` and `TraceContextFftExt`** (#2525, merged as #2531).
  The linalg and fft families now have the `TraceContext` entry point the other
  families already had: the context method takes the context's `TraceValue`
  inputs with a `&self` receiver, and the existing `TracedTensorLinalgExt` /
  `TracedTensorFftExt` methods delegate to it in one line, so both spellings
  record the same operations. Both traits are re-exported from their crate
  preludes. This is additive.

- **`tenferro_tensor::capability_entry`** (#2483). It is the one lookup rule
  behind `TensorBackendCapability::capability` and `::require_capability`: the
  backend id, operation, dtype and optional capability axis are matched in one
  place, so a kernel that needs to know whether its table admits a dtype calls
  the same code the trait does instead of repeating the scan next to a second
  error message. `CpuEngine`'s analytic dtype gate now goes through it.
- **One host narrowing for borrowed reads: `TensorRead::try_host(op)`,
  `TensorView::try_host(op)` and `TypedTensorView::try_host(op)`.** Each
  returns a host-marked view (`TensorView<'_, Host>` /
  `TypedTensorView<'_, T, R, Host>`) when the read borrows host elements, and
  otherwise a `RuntimeState` error naming `op` (backend storage) or an
  `UnsupportedDType` error naming `op` (a `Tensor::external` payload). The
  host-marked views widen back without copying (`into_dynamic`), and
  `TensorView<'_, Host>` reports `dtype`, `shape` and `is_owned_layout`.
  `TensorView` gains a defaulted representation parameter
  (`TensorView<'a, D: Representation = Dynamic>`); every existing spelling
  `TensorView<'a>` still names the same type.
- **The same host narrowing for write targets: `TensorWrite::try_mut_host(op)`,
  `TensorViewMut::try_mut_host(op)` and `TypedTensorViewMut::try_mut_host(op)`**
  (#2499). Each returns a host-marked mutable view (`TensorViewMut<'_, Host>` /
  `TypedTensorViewMut<'_, T, R, Host>`) with the read side's errors: a
  `RuntimeState` error naming `op` for backend storage and an `UnsupportedDType`
  error naming `op` for a `Tensor::external` payload. A host-storage label is
  preserved, not rewritten: construction and `set_placement` reject Device/Managed
  on host storage.
  The host-marked mutable views widen back without copying (`into_dynamic`),
  and `TensorViewMut<'_, Host>` reports `dtype`, `shape` and `strides`.
  `TensorViewMut` gains a defaulted representation parameter
  (`TensorViewMut<'a, D: Representation = Dynamic>`); every existing spelling
  `TensorViewMut<'a>` still names the same type.
- **`tenferro_linalg::error::map_error` is public** (#2462). It is the
  translation tenferro's own linalg entries apply to a `tlinalg` failure, so a
  caller that runs `tlinalg` factorizations itself reports the same error
  tenferro would instead of copying a variant table. Its rustdoc states the
  contract: the `op` argument names the result, each `tlinalg::Error` variant
  maps to one documented tenferro variant and kind, and a variant a later
  `tlinalg` adds becomes `Error::Internal` with its `Debug` text. It never
  panics. Available with the `native` or `blas` feature.
- **The BLAS-provider lane boundary is documented** (#2463) in the CPU execution
  and backend-choice guides and on the `TensorDot` entries of `CpuEngine`. A
  vendor call takes the whole engine and the library's own threads, so a
  context budget is not honoured there. Lanes must not enter the vendor
  provider concurrently unless the library tolerates it. Only the native
  provider has a per-context entry, and tenferro offers no wrapper that
  simulates per-lane widths.
- **Borrowed-`Exec` factorization entries with typed outputs** (#2462):
  `svd_with_exec`, `svd_values_with_exec`, `qr_with_exec`, `eigh_with_exec`,
  `eigh_values_with_exec` and `eig_values_with_exec` in `tenferro-linalg`
  (`native` only). They run on a caller's `Exec` bundle and `BufferPool`, read a
  `[m, n]` or batched `[m, n, b..]` view in place (a negative stride is
  `Unsupported`), take every output and workspace from that pool, and return
  typed tensors: singular values and Hermitian eigenvalues in
  `LinalgScalar::RealScalar`, general eigenvalues in `LinalgScalar::Complex`.
  The engine entries now run the same functions and only erase the results, so
  both give bit-identical outputs. `LinalgScalar` gains `RealScalar`, and its
  `Complex` now also implements `PoolScalar + Default`.

### Changed

- **`SvdDriver` and `EighDriver` name an algorithm family, not a cuSOLVER
  routine** (#2516). `SvdDriver::{Gesvdj, Gesvd, Xgesvdp}` became
  `{Jacobi, QrBased, Polar}` and `EighDriver::{Syevd, Syevj}` became
  `{DivideAndConquer, Jacobi}`; `Auto` and every derivation are unchanged, and
  the variant docs now state the efficacy and keep one line naming the routine
  the CUDA provider maps the family to. The long cuSOLVER notes (the
  `h_err_sigma` guard, the batched entry points, the older-library fallback)
  moved to `gpu/linalg.rs` beside the dispatch that owns them. The docs of
  `TensorReadLinalgExt`'s borrowed entries no longer promise a faer-shaped
  eligibility rule: the public contract says a provider may read the view in
  place and otherwise materializes once inside its own boundary, and the
  predicates (`faer_strided_ok` for the CPU lane, `to_contiguous_view` for the
  CUDA lane) are documented on the provider side. `tenferro_cpu::faer`'s
  re-export doc now states that no tenferro function takes a faer type in its
  signature. This is a source-breaking rename of public enum variants.
- **One host/device answer: `is_host_memory()` on `TypedTensor`, its views,
  `Tensor`, `TensorRead`, `TensorWrite` and `TensorViewMut`** (#2484). The
  payload decides — a plain host owner, a host slice and a CPU-resident
  allocation group are host memory, a backend buffer is not — and
  `Placement::memory_kind` never does. `TensorRead::try_host`,
  `try_mut_host`, the CPU provider's operand admission and linalg's borrowed
  entries all run this one predicate, so a tensor can no longer be host memory
  to linalg and device memory to the CPU provider. `TypedTensor::set_placement`
  now returns `Result` and refuses `MemoryKind::Device` or `Managed` on a plain
  host payload, which is the contradiction that made those two paths disagree;
  a host payload keeps a host label instead of being rewritten on the way into
  `Host`. The opposite direction stays legal: a backend handle is opaque to the
  tensor crate and the runtime labels one with the caller's storage class, so
  relabelling a backend payload is still accepted. Callers of `set_placement`
  handle the `Result`; the pinned-host and CPU-affinity relabels it exists for
  are unchanged.
- **One mutable-layout legality rule: `TensorLayout::validate_mutable_no_overlap`
  now runs `strided_view::is_injective_layout`** (#2484), the analysis that
  already guards strided-rs' own mutable kernels, and `tenferro-tensor-core`
  depends on `strided-view` for it. The local stride-span proof and its
  4096-element exact-enumeration ceiling are gone, so an injective interleaved
  layout such as `[3, 1500]` with strides `[2000, 3]` is accepted for writing
  instead of being reported as `OverlappingMutableLayout`. Genuinely overlapping
  layouts still get that error, and an element count that does not fit `usize`
  still gets `IntegerOverflow`.

- **`sum`, `sum of squares` and `prod` accept a zero-length reduced axis and
  return the fold's own unit** (#2453). `reduce_sum` / `reduce_prod` on a
  `[0, 2]` input over axis 0 now yields `[2]` filled with `0` / `1` instead of
  the previous `InvalidArgument`, on both the owned and the borrowed-view CPU
  entries and on the CUDA entries, and for every dtype the fold supports
  (`F32`, `F64`, complex, `I32`, `I64`). The result follows the shape rule the
  operation already had: a reduced axis is empty, so every kept position is the
  identity, and a result whose kept extent is itself zero stays empty.
  `max` and `min` keep the typed `InvalidArgument`: they have no finite
  identity, and reporting a sentinel would invent a value the input never held.
  An empty *axis list* still returns the input unchanged for `sum` and `prod`;
  sum of squares returns the squared input instead.
- **`rem` differentiates away from its discontinuities in the semantic AD
  transforms** (#2454). `rem(x, y) = x - trunc(x / y) * y` is linear in `x` with
  slope `1` and in `y` with slope `-trunc(x / y)`, so `linearize` emits
  `dx - trunc(x / y) * dy` and the reverse rule emits `1` and
  `-trunc(x / y)` times the cotangent. `trunc(x / y)` is built in the core
  vocabulary as `q - rem(q, 1)`, without a separate primitive. The graph and
  the primal can disagree when `x / y` rounds across an integer, because the
  emitted quotient is the rounded one. The rule is
  inactive for integer and complex inputs, which have no such derivative, and
  `compare` remains explicitly inactive. This changes
  `tenferro_ops::ad::support`: `Rem` is `direct_support!`, not
  `nondiff_support!`. The derivative is undefined at `y == 0` and at a nonzero
  integer quotient; `x == 0` is differentiable (`rem(x, y) == x` near it). Those
  single points are left out rather than given a one-sided value.
- **The CPU linalg and reduction entries narrow each operand to `Host` once
  and no longer re-check placement below that point.** The
  `ensure_host_tensor` / `ensure_host_tensor_read` pre-checks (55 call sites in
  `tenferro-linalg`, 5 in `tenferro-cpu`) and the helpers themselves are
  removed; every `LinalgBackend` method and
  reduction entry calls `try_host` on its operands at the boundary, and the
  private entry functions and provider kernels take host-marked views. A
  backend-buffer operand is still refused with `RuntimeState` at the CPU
  boundary (the message now reads "CPU backend received a backend buffer;
  download the tensor to host before CPU execution" for linalg too). Two
  behaviour differences: a borrowed view that already covers its buffer in
  compact column-major order is no longer copied before a non-faer linalg
  route, and a host-resident operand is admitted without a placement check:
  `set_placement` refuses a device or managed label on host storage, so a
  native host payload's label cannot disagree with its storage.
- **`TypedTensor::set_placement` and `set_cpu_affinity` exist only on the
  `Dynamic` representation.** A `Host` or `Gpu` owner keeps the placement it was
  built with, so a statically host-owned tensor can no longer be relabelled as
  device memory; only the runtime union can carry a placement that disagrees with
  its storage. `Representation` gains `default_placement()`, the placement a
  representation's owner receives when none is supplied (unpinned host memory,
  no device, no CPU affinity, for all three). Migration: relabel through
  `into_dynamic()`, as in `let mut t = host.into_dynamic(); t.set_placement(p)?;`.
  Every in-repository caller already held a `Dynamic` tensor.
- **`TypedTensor::into_host` makes `Host` evidence without rewriting the label.**
  The narrow keeps `PinnedHost` / `UnpinnedHost` (and any `cpu_affinity`);
  a plain host payload cannot carry `Device` or `Managed` (construction and
  relabelling reject those), and `Other(label)` is kept. A value labelled
  device-resident that is narrowed to host used to come out still claiming a
  device, which is why every
  entry point had to re-check the label at run time (`ensure_host_tensor`, 72
  call sites). Those checks are removed in the following change; this one only
  establishes the invariant they were compensating for. A disagreeing label
  survives only through `Tensor::external_with_placement`, which stores what it
  is given; `tests/ui/storage/fail/host_placement_is_not_settable.rs` pins the
  other half: the compiler refuses `set_placement` on a `Host`-typed value
  (`E0599`).
- **The dependency pins move to the `threadteam` 0.5 line** (#2494):
  `threadteam` 0.5.1, `strided-{basic,perm,kernel,nn,fused}` 0.12.0,
  `strided-view` 0.7.1, `t4a-faer` 0.32.0, `tcontract-exec` 0.11.0,
  `tlinalg` 0.10.0 and `cpueinsum`/`cpueinsum-blas` 0.11.0. This is breaking for
  a host even though no tenferro signature moved: an `Exec` carries a
  `threadteam` 0.5 `TeamExec`, so the pool, the token and the `Exec` must come
  from the same generation, and two `threadteam::Exec` types cannot meet in one
  graph. Before this the workspace compiled with 128 `E0308`s. `tlinalg` 0.10
  also writes the SVD and Hermitian spectra as `<T as ScalarEntity>::Real`,
  which is the type tenferro already returned, so the pooled pass that converted
  one to the other is deleted rather than adapted.
- **`TensorRead::tensor_view`, `TensorValue::tensor_view` and
  `TensorValue::tensor_read` return `Option`** (#2486). They answer `None` for a
  tensor built with `Tensor::external`, whose caller-owned element type has no
  preset-scalar `TensorView` (for `tensor_read`, only when the view layout
  differs from the stored tensor's). Before, they aborted with
  `unreachable!("views cover the preset scalars")`. Callers that already return
  `Result` now report that case as a typed error: `TensorRead::as_slice` and the
  CPU engine's `download_to_host`/`upload_host_tensor` return
  `Error::UnsupportedDType` instead of aborting. Migration: `read.tensor_view()` becomes
  `read.tensor_view().ok_or(..)?`, or a `match` on `Some(TensorView::..)`.

- **The CPU complex SVD and `eigh` no longer allocate outside the session
  pool** (#2462). The real spectrum is gathered into a pooled lease instead of
  a fresh `Vec`; the recorded steady-state ceiling of a complex SVD or `eigh`
  drops from 5 to the 1 allocation now measured. The `blas` route keeps the spectrum real instead of widening it to the
  complex scalar and narrowing it again.
- **CUDA reductions cost about 20 µs less per standalone call.** `tenferro-gpu`
  reductions now wait once per call instead of once per pass plus once more for
  the result squeeze. They write the squeezed result directly and no longer
  zero-fill destinations their kernels overwrite completely. For example, a full
  `reduce_max` of 1M `f32` values on an A100 drops from 50.8 to 30.2 µs. Result
  values are bit-identical (#2406).

### Removed

- `tenferro_runtime::dim_expr_to_sym_dim_public` (`#[doc(hidden)]`) is gone
  (#2443). It turned a program's `DimExpr::InputDim { input_idx, axis }` into
  `SymDim::tensor_axis(input_idx as u64, axis)`, a value indistinguishable from
  the axis of the traced handle whose id happens to be `input_idx`, so a
  conversion given one read the other's axis. A program position has no meaning
  as a `SymDim`, and no public path produces one any more. Callers migrate per
  extent: an extent that does not depend on inputs is
  `SymDim::from(expr.eval(&[])?)` (`DimExpr::eval`); a symbolic extent of a
  traced value is `TracedTensor::axis_sym_dim(axis)` (or `sym_shape()` /
  `sym_size(axis)`) on the handle that owns it, for example the program output
  or the leaf returned by the `TraceContext::input_*` constructor of that input.
- The unused `rocm` placeholder feature is gone from `tenferro-gpu` and from the
  five crates that forwarded it (`tenferro-ad`, `tenferro-einsum`,
  `tenferro-fft`, `tenferro-linalg`, `tenferro-internal-ops`): no code was gated
  on it and HIP/ROCm has no implementation. A consumer that enabled or forwarded
  `rocm` drops it from its feature list (#2310).

### Fixed

- **A serial `native` c64 contraction takes faer on every host class again**
  (#2524). `default_faer_limit` had narrowed 0.9.0's rule to `x86_64-avx2` at a
  thread budget of one, which put `x86_64-avx512` and `aarch64` back on
  tcontract's packed driver for c64 above `m*n*k = 1 << 17` without a
  measurement behind the exception (1.28x to 1.45x slower per call in the
  reported downstream workload). A budget of one now lifts the c64 bound on
  every `HostClass`, and the test enumerates every variant so a narrowing
  without a measurement fails there. Wider budgets keep the default.
- **Traced einsum broadcasts a singleton contracting extent the way eager and
  concrete einsum already do** (#2554). `allow_broadcast` was derived from the
  presence of `...` alone, so `trace.einsum(&[lhs, rhs], "ij,pqj->pqi")` with
  `[2, 1]` and `[4, 2, 3]` recorded `require_equal(1, 3)` and failed at graph
  compile while the eager and concrete surfaces returned `[4, 2, 2]`. Every
  eager and traced entry point now takes that decision from one shared
  `util::requires_broadcast`, which compares each extent pair that is constant
  at trace time and skips the symbolic ones instead of guessing. A label
  repeated inside one operand stays an exact diagonal, which
  `infer_output_meta` now enforces whether or not the flag admits a broadcast
  between operands.
- **A borrowed linalg entry refuses an empty operand with a negative stride**
  (#2505). The six `*_with_exec` factorizations validated the layout inside
  `raw_view`, which the zero-dimension shortcut returned before, so a `[3, 0]`
  or `[0, 0]` view whose remaining axis was reversed came back with empty
  outputs while the same layout on a non-empty operand was `Unsupported`. The
  stride rule now runs before the shortcut, so the empty operand fails with the
  non-empty error, variant and message included. Every other input, the
  shortcut's own results included, is unchanged.
- **The borrowed entries' storage guarantee is scoped to the payload and the
  workspace** (#2505). The rustdoc said tenferro "allocates nothing outside"
  the caller's `BufferPool`, but a view's and an output's dims and strides are
  shape metadata: inline up to `INLINE_RANK` (8) axes, heap-allocated above
  that, so a rank-9 operand allocates a few small metadata blocks per call. The
  contract now says what it covers, and `tests/cpu_linalg_allocation.rs` carries
  a rank-8 row (no allocations) beside a rank-9 row (some), so the wording and
  the measured counts can only move together.

## [0.10.0] - 2026-11-06

This section carries the one entry that was already true of the published
0.10.0 tree (built from `fd5fc73de6`); every entry above it describes a change
made after that commit.

### Changed

- **Traced values are owned by a `TraceContext`.** `TracedTensor` no longer
  carries its own graph, so context-free constructors, `TracedTensor::graph()`
  and the public `id`/`rank`/`dtype`/`val` fields are gone. See
  [`docs/design/traced-over-trace-context.md`](docs/design/traced-over-trace-context.md)
  §3.9 for the complete list and
  [`docs/guides/custom-operations.md`](docs/guides/custom-operations.md#migrating-a-context-free-constructor)
  for the one-line shape of the migration.
  - Extension authors: `TracedTensor::input_concrete_shape(dtype, shape)` becomes
    `<ctx>.input_concrete_shape(dtype, shape)`, and a traced value can only be
    combined with values from the same context.
  - `GraphCompiler::compile_many` requires at least one output; a zero-output
    program is built with `SemanticProgramBuilder::finish(&[])`.
  - AD seeds of an externally defined scalar must carry that scalar's canonical
    identity, which the context constructors now supply.
