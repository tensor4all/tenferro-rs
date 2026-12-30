# Changelog

All notable changes to the `tenferro-*` crates are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **CPU positive-diagonal QR through `tlinalg::qr::qr_positive_into`** (#3480,
  #3491): `tenferro-linalg`'s CPU `qr_with_options`, `qr_with_options_read`,
  and `qr_read_into` routes now use `tlinalg::qr::qr_positive_into` instead of
  a second host gauge pass. Results change in the edge rows of `tlinalg`'s
  `positive_gauge` rule (overflow keeps the unit phase and sets `R_jj = +inf`
  instead of zeroing `Q` and `R`; non-finite complex diagonals keep the
  real-axis phase and leave off-diagonal entries finite instead of spreading
  `NaN`; `-0.0` canonicalizes to `+0.0`) and in the last bit of ordinary
  complex values. CPU and CUDA differ in those edge rows until
  `tensor4all/t4a-cuda-kernels#92` lands. `qr_read_into` / `qr_into` with
  compact destinations also now accept negative-stride inputs via the
  allocating fallback for both `QrGauge::Raw` and `QrGauge::PositiveDiagonal`,
  matching the API registry contract.

## [0.19.1]

### Added

- **AD through extension sub-programs** (#3345, #3456), in traced programs:
  rule requests gain `subprograms()` and `subprogram_ad()`, `SubprogramAd`
  differentiates a sub-program with the enclosing transform's rules and cache,
  and `SemanticAdProgram::into_subprogram`, `SemanticProgramBuilder::inline`
  and `Subprogram::close` attach or apply the result. Eager execution keeps
  returning typed errors for operations with sub-programs.

### Changed

- **Linalg AD without dense selector matrices** (#3440): wide QR and
  rectangular LU derivatives use Slice/Pad/Concatenate instead of indicator
  matrix GEMMs, with Pad/EmbedDiag fragment shape inference.
- **Per-operation eager AD residual retention** (#3467): `LinalgAdRule`
  implements `residual_mask_for_op`, and QR linearization reuses the existing R
  output.
- **Inline untracked eager tensors** (#3452): untracked results stay inline
  until a clone, view or trace capture needs a shared container.

### Fixed

- **Rectangular SVD and `pinv`** (#3441): regularized SVD complement
  projections, overflow-free scaled Lorentzian factors, and finite-`rtol`
  validation in every `pinv` entry point.
- **Eager and traced second derivatives of `svd` agree** (#3449), including
  reused primal factorizations for singular values and eigenvalues.
- **Reverse mode over symbolic lengths** (#3465): concatenate, slice, pad and
  dynamic update VJP rules use run-time shapes for symbolic and bounded lengths.
- **Bounded VJP runtime shapes** (#3469): VJP shape comparison handles bounds and
  preserves the runtime shape of bounded inputs through reshape, broadcast, and
  reduction cotangents, including reduced singleton axes.
- **`Div` derivatives at extreme denominators** (#3446, #3455): sequential
  division avoids C32/F32 overflow and underflow.
- **cuTENSOR plan handle lifecycle** (#3459): one tracked handle group per plan
  with unified reverse-order teardown.
- **Zero-column CPU LU** (#3440) returns the identity permutation.

### Documentation and CI

- Destination blocker gate and per-backend evidence (#3438), published optional
  adapters in the release documentation (#3443), rules fetch command and
  repository checks (#3460, #3445, #3444, #3450, #3448).

## [0.19.0]

### Breaking changes

- **New methods and associated types on the public operation traits, and the
  traits are sealed** (#3295, #3341, #3351, #3353, #3355, #3356, #3357, #3358,
  #3360, #3361, #3362, #3364, #3365, #3366, #3375, #3383, #3431): `CoreOps`
  gains `reduce_{sum,mean,max,min,prod}_keepdims`, `expand_dims`, `squeeze`,
  `moveaxis`, `zeros_like`, `ones_like`, `matmul_into`, `dot_general_into` and
  the concrete overwrite `_into` methods; `LinalgOps`, `TracedLinalgOps` and
  `EagerLinalgOps` gain `outer`, and `LinalgOps` gains the concrete linalg
  `_into` methods. `CoreRepr` gains `RealRepr`/`BoolRepr` and `LinalgRepr`
  gains `IndexRepr`/`ComplexRepr` without defaults. The operation traits are
  sealed: each carries a hidden required method taking a crate-private token,
  so downstream crates cannot implement them. `cargo semver-checks
  --release-type minor` reports `trait_method_added` on `CoreOps` and on
  `LinalgOps`, `TracedLinalgOps` and `EagerLinalgOps`, `trait_newly_sealed` on
  the same traits, and `trait_associated_type_added` on `CoreRepr` and
  `LinalgRepr`.
- **`ExtensionOp::fusible_elementwise_body` returns `Option<FusibleBody>`**
  (#3346): it returned the backend plan type `ElementwiseFusionPlan`, which was
  `#[doc(hidden)]`. Build the body with `FusibleBody::builder`; `FusibleBody`,
  `FusibleBodyBuilder`, `FusibleValue` and `FusibleOp` are public in
  `tenferro_tensor::fusible` and re-exported from
  `tenferro_runtime::extension`. Code that keeps the default `None` is not
  affected. Bodies cannot carry scalar constants yet.

### Added

- **Array API composites** (#3295, #3341, #3383): added
  `reduce_{sum,mean,max,min,prod}_keepdims`, `expand_dims`, `squeeze` and
  `moveaxis` to the concrete (`CoreOps`), traced and eager layers; added
  `zeros_like` and `ones_like` to the concrete, traced and eager layers and
  rank-1 `outer` to `tenferro-linalg` (`LinalgOps`, `TracedLinalgOps`,
  `EagerLinalgOps`). They compose existing primitives, so no backend kernel or
  AD rule is added. `zeros_like`/`ones_like` read only shape and dtype
  metadata and are non-differentiable; `outer` requires rank-1 operands and
  differentiates through `dot_general`. On the traced surface shapes may be
  symbolic, except that a listed `squeeze` axis must be known to be 1 at trace
  time. Only CPU execution is verified.
- **Extension operations can call sub-programs** (#3345, #3395): in traced
  execution on CPU engines, `TraceContext::add_extension_with_subprograms` and
  `SemanticProgramBuilder::add_extension_with_subprograms` attach recorded
  programs to an operation; preparation prepares the callees with the outer
  program, and `define_extension_runtime!` gains the opt-in
  `execute_with_subprograms` key whose context runs them with
  `run_subprogram_into` on the engine and extension caches the command already
  holds. A program with calls is specialized on the rank and every extent of
  its inputs. Eager execution and AD through calls are not supported and return
  typed errors. `ExtensionOp` gains defaulted `subprogram_count` and
  `infer_subprogram_inputs`, and `PreparedOperationExecutor` a defaulted
  `supports_subprograms`.
- **Destination mode matrix** (#3372, #3350): the API registry now carries a
  generated destination mode matrix (current/target/planned modes and
  intentional omissions) for every core and linalg entry, with a workspace
  check that rejects missing decisions and out-of-policy declarations for the
  target. No runtime behavior or signatures changed.
- **Destination classification for view transforms and aliasing** (#3403,
  #3359): every core and linalg registry entry now declares
  `destination_class` (`materializing`, `view_transform`, `non_concrete`,
  `opaque_state`) and a `destructive_aliasing` decision, with `view_route` and
  one-line rationales for the eight layout transforms and ten entries without a
  concrete receiver. The macro rejects a new `destination_policy;` entry
  without those decisions, the generated destination matrix records the class,
  route, aliasing and omission reason, and `docs/design/output-modes.md`
  documents metadata views versus materialization, the copy recipe for views,
  the external FFT `_in_place` exceptions E01/E23 and the unchanged functional
  AD boundary.
- **`matmul_into` and `dot_general_into`** (#3375, #3353): exposed on the
  concrete typed and erased `CoreOps` surfaces with all three `Dest` modes
  (`Overwrite`, `Accumulate`, `Scaled`), dispatching through
  `Engine::dot_general_read_into_accum`. `dot_general_into` also takes
  `DotGeneralOptions` to conjugate either operand; `matmul_into` does not
  conjugate. A destination that overlaps an input is rejected before anything
  is written. Traced and eager layers remain allocating.
- **Conjugation through destination-aware dot execution** (#3376, #3352):
  left and right `dot_general` operand conjugation now has one tested and
  documented route through every `Dest` mode on the CPU engine and on
  providers that use the trait defaults. The default
  `TensorDot::dot_general_read_into_accum` refuses a destination outside host
  memory with `Unsupported` (or `ReadOnlyStorage` for read-only storage) before
  the contraction runs.
- **Overwrite destinations for solve, lstsq, inv and pinv** (#3392, #3364):
  `full_piv_lu_solve_into`, `lstsq_into`, `inv_into` and `pinv_into`
  (`Dest::Overwrite`, concrete layer) write into caller-owned destinations.
  They keep the algorithm, tolerance and shape rules of the allocating
  entries; `lstsq_into`, `inv_into` and `pinv_into` still allocate their
  intermediates. `LinalgBackend` gains the hook
  `full_piv_lu_solve_read_into` with a copying default. On CUDA, `inv_into`,
  `lstsq_into`, `solve_into` and `triangular_solve_into` run the owned solve
  and copy the result on the device; `full_piv_lu_solve_into` stays
  unsupported there.
- **Concrete overwrite destinations for core operations** (#3351, #3355,
  #3356, #3357, #3358): same-dtype unary operations (`exp_into`, `sign_into`,
  `log_into`, `expm1_into`, `log1p_into`, `erf_into`, `erfc_into`, `sin_into`,
  `cos_into`, `tanh_into`, `sqrt_into`, `rsqrt_into`, `sigmoid_into`,
  `silu_into`, `softplus_into`, `gelu_into`, `gelu_tanh_into`),
  binary/clamp/scaling operations (`rem_into`, `pow_into`, `xlogy_into`,
  `maximum_into`, `minimum_into`, `clamp_into`, `scale_real_into`,
  `scale_complex_into`), result-typed operations (`abs_into`, `compare_into`,
  `where_select_into`, `convert_into`, `cast_into`) and reductions including
  the five `*_keepdims_into` forms validate the destination through one shared
  preflight (mode, writability, dtype, shape, layout, placement, input
  overlap) before provider work and copy a same-device result temporary.
  `neg_into`/`conj_into` signatures are unchanged.
- **Structural, indexing and normalization overwrite destinations**
  (#3360, #3361, #3362): `tril_into`, `triu_into`, `extract_diag_into`,
  `embed_diag_into`, `pad_into` and `concatenate_into` compute through the
  structural read entries and copy the result with `copy_read_into`;
  `gather_into`, `scatter_into`, `dynamic_slice_into`,
  `dynamic_update_slice_into` and `take_along_axis_into` overwrite through the
  allocating route and validated copy path; `softmax_into`,
  `log_softmax_into`, `masked_softmax_into`, `masked_log_softmax_into`,
  `layer_norm_into` and `rms_norm_into` overwrite through the existing provider
  route and validated copy path. Traced and eager surfaces remain allocating.
- **Overwrite destinations for LU, rank-revealing QR and spectral linalg**
  (#3366, #3365): `full_piv_lu_into`, `full_piv_lu_truncated_into`,
  `householder_qr_into`, `lu_into` and `rank_revealing_qr_into`, plus
  `eig_into`, `eigvals_into`, `det_into`, `slogdet_into` and `norm_into`
  (`Dest::Overwrite`, concrete layer) write into caller-owned destinations.
  `eig_into`/`eigvals_into` read batched inputs in place; `eig_into`,
  `det_into`, `slogdet_into` and `norm_into` keep their destinations atomic on
  failure.

### Changed

- **The unmasked `f64` softmax forward runs `strided_nn::row` on the CPU**
  (#3340, #3138 M2): short rows only. Results can differ from before in the
  last bits, because the sum order changed and the last step multiplies by the
  reciprocal of the sum. `f32`, the log and masked forms, long rows and the
  backward are unchanged.
- **Warm CPU linalg scratch** (#3393, #3367): the CPU provider scratch of
  `solve`, `cholesky`, `eigh`, `svd` and the other faer-backed families no
  longer depends on the operand's dtype. A warm region leased for an `f32` or
  `Complex32` call now also serves a later `f64` or `Complex64` call that needs
  no more bytes, which used to allocate a second region. No API or numerical
  change. The input copies, output-sized temporaries and scratch ownership of
  the five `_into` paths are now measured by the CPU linalg allocation suite
  and tabulated next to the direct routes.
- **Compiler avoids cloning contractions and multi-use producers while sinking
  conjugation** (#3347): `conj_sinking` no longer sinks `Conj` through
  contractions or multi-use producers, and backward-liveness slot-use counting
  lets dead producers from earlier passes not stall single-use chains. On a
  complex MPS/MPO reverse-mode graph (L=20, chi=8), prepared commands drop from
  6,069 to 528, retained bytes by 5.3x, prepare time by 70.3x and steady-state
  traced iteration time by 21.4x with machine-precision parity.
- **Matrix 2-norm reads a strided host view in place** (#2636): `norm_with`
  with `ord = ±2` and two leading matrix axes sends a non-compact CPU host
  input through the SVD read hooks instead of `to_contiguous_read`, so a rank-2
  strided view is decomposed without an input-sized staging copy. No value,
  dtype, shape or error change.
- **CUDA contraction destinations classify direct writes and refuse unsupported
  destinations explicitly** (#3368): the CUDA capability table records
  `dot_general` owned writes as `write_output: Native` and strided or offset
  destination views as `strided_output: FallbackCopy` (one same-device compact
  scratch plus copy, no host transfer). `dot_general_read_into` and
  `dot_general_read_into_accum` validate metadata, read-only storage,
  destination residency and domain, the view rank limit and contraction dtype
  before staging an operand or allocating scratch; a host owned destination is
  an explicit `Unsupported` refusal instead of a late storage error.
- **Metal refuses destination contractions before any work** (#3369):
  `matmul_into` and `dot_general_into` on `MetalEngine` return a typed error
  from metadata alone for every dtype, coefficient, conjugation flag and
  destination layout. The Metal capability table lists `dot_general` as
  unsupported on every axis.
- **Dependency updates**: align `strided-*` to `0.19.3`, `colmat` to `0.37.1`,
  `tlinalg` to `0.17.1` and `threadteam` to `0.7.5`.

### Fixed

- **Fused NormRow LayerNorm input VJP on large-offset rows** (#3411): the
  fused CPU, composite and XLA closed forms subtracted `mean(g)` from the
  uncorrected cotangent, assuming the rounded centered row sums to zero. It
  affects rows whose offset is so large that the centered row no longer sums to
  zero after rounding (for example `[2^52, 2^52 + 1]`), where it returned a
  spurious gradient of order `1` instead of the primitive backward pass value
  (about `[-1.414e-5, 1.414e-5]` for `dy = [0, 1]`, `eps = 1e-5`); all three now
  center the corrected cotangent `g_c = g - xhat * mean(g * xhat)`. Affects
  0.17.0 (#3331, commit `417b3a69`).
- **Per-node eager `jvp` derives only the tangents the result needs** (#3338,
  #3235, #3262): for a multi-output operation the per-node forward walk derived
  and executed the tangent of every output, so `jvp` of a function of the
  singular values also paid for the singular-vector tangents. The walk now
  passes each fragment only the outputs that reach the differentiated value,
  covering recorded and `no_grad` `jvp`, including `jvp` inside higher-order
  derivatives. Derivative values and the public API are unchanged.
- **CPU norm-row VJP saved statistic shape validation** (#3382, #3381):
  saved CPU norm-row VJP statistics now require the exact reduced shape,
  matching runtime composite validation without changing arithmetic.
- **Empty-axis NormRow statistics and XLA epsilon validation** (#3385, #3380):
  empty-axis NormRow statistics and their tangents stay zero for both static
  and runtime-resolved extents, and invalid epsilon is rejected in XLA
  lowering even when the program bypasses eager validation. Positive axis
  lengths retain the same denominator.
- **CPU dtype refusals name the unsupported dtype**: `clamp`, `div` and `pow` on
  a dtype they have no kernel for reported a mismatch between two equal dtypes
  (`expected I64, actual I64`), and `matmul` / `dot_general` on integers or
  `Bool` reported `ContractionScalar::one: ... actual F32`. They now return
  `Error::Unsupported` or `Error::UnsupportedDType` with the supported dtypes,
  instead of `Error::Validation` with `DTypeMismatch`. The message of `erf`,
  `erfc` and `xlogy` on complex input no longer lists the complex dtypes as
  supported. Operands of two different dtypes are still a `DTypeMismatch`.
- **Extension output metadata is validated against `infer_output_meta`**
  (#3420): after extension execution on compiled `Runtime::run` and eager
  paths, output count, concrete shape constraints, per-output dtype, rank and
  concrete inferred axes are checked, and a fusible elementwise body is spliced
  only when the declared output shape equals every input's shape.
- **Solution `_into` destinations are preflighted and CUDA `pinv_into` stages
  its closing contraction** (#3401): on CUDA, `pinv_into` stages the closing
  contraction in a device temporary and copies into the destination only after
  success, refusing a destination view wider than the CUDA dot copy ABI's rank
  limit before the SVD. The `full_piv_lu_solve_into` fallback preflights
  destination writability and CPU-engine support before factorizing.
- **Eigh/SVD AD protects the spectral Cauchy diagonal** (#3427): the
  off-diagonal spectral Cauchy factor is masked to zero on the diagonal and its
  reciprocal adds `I` to the denominator, preventing `1/eps^2` absorption in
  F64/C64 and NaN underflow in F32/C32 second-order derivatives.
- **F32 division derivatives avoid denominator squaring underflow** (#3428):
  the `Div` JVP/VJP denominator term uses two successive divisions for F32 so
  extreme representable denominators (including `eps^2`) stay finite and exact.

### Documentation

- **Reusable CPU solve and blocked accumulation examples** (#3390, #3416):
  `crates/tenferro-linalg/examples/reusable_solve.rs` and
  `blocked_accumulation.rs`, plus the linear-algebra guide, document reusable
  solve destinations and blocked accumulation.
- **tenferro-sci-rs version pairing and workspace versioning rules** (#3344):
  the README, repository rules, API index and migration guide document how
  tenferro-sci-rs versions pair with tenferro-rs and how workspace versions are
  chosen.
- **Publish-layout check and MPI/HDF5 README versions** (#3337): align the
  tenferro-mpi and tenferro-hdf5 README versions to 0.17 and check them in
  `scripts/check-publish-layout.py`.
- **XLA fusion report documentation** (#3339, #3343): record the XLA CPU
  optimized-HLO observation and A100 report command, and make the command
  block copy-runnable with whitespace-free path validation.
- **Destination policy CI gate and API docs** (#3391): gate the destination
  policy, compiled `_into` methods and eager/traced immutability in the API
  registry conformance check, and document the gate and per-backend summary in
  the API grammar and output-mode design docs.
- **Release evidence labels** (#3425): label the 0.14.0 A100 acceptance
  figures in the release notes as recorded, not re-measured.

## [0.17.0]

### Breaking changes

- **`ExtensionCacheStore::put` and `put_with_retained_bytes` return `bool`**
  (#3233, #3311): both returned `()` before. They now return `true` when the
  entry is retained and `false` when the entry alone exceeds the store's byte
  limit. Code that expects `()` from the call, such as a `match` arm or a
  closure with a unit result, no longer compiles; discard the result there
  (for example `store.put(key, value, bytes);`).
- **Prepared operation specialization accessors were removed** (#3315):
  `PreparedOperation::specialization` and `PreparedOperationPlan::specialization`
  no longer exist. The prepared program owns a single specialization projection
  shared with its cache key; operation implementors no longer store or expose a
  copy. Core adapters can declare minimum input requirements with
  `CorePrepareContext::widen_for`.
- **FFT, einsum, and tropical moved out of this workspace** (#3316):
  `tenferro-fft`, `tenferro-einsum`, and `tenferro-ext-tropical` are now
  published by [tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs).
  Use that repository's release versions for these dependencies.
  `tenferro-linalg` stays in tenferro-rs.
- **`Engine::softmax_read` was removed** (#3327): use `softmax` for the
  forward pass and AD for the softmax backward pass. The replacement engine
  hook, `Engine::softmax_row_read`, is doc-hidden and intended for backends.
- **Two exhaustive enums gained variants** (#3327, #3331): `PrimitiveOpKind`
  (`tenferro-core-ops`) and `StdTensorOp` (`tenferro-internal-ops`) now have
  `Softmax`, `SoftmaxVjp`, `NormRow`, `NormRowVjpInput` and `NormRowVjpParams`.
  A `match` without a wildcard arm needs them. In `PrimitiveOpKind` the numeric
  discriminants of the 26 variants from `Transpose` to `RngInteger` moved up by
  5.
- **`EagerRuntimeCacheStats` gained two fields** (#3310):
  `prepared_derivatives_jvp` and `prepared_derivatives_vjp`. Struct literals
  and exhaustive patterns must include them.

### Added

- **Engine-level extension cache limits** (#3233, #3311):
  `CpuEngine::extension_cache_limits` / `set_extension_cache_limits` and the
  `CudaEngine` methods of the same names read and set the store's entry-count
  and retained-byte limits without taking and restoring the store. The default
  is unchanged (256 entries, 64 MiB). Shrinking a limit evicts immediately, and
  a limit set while the store is lent out is applied when it is restored.
- **`ExtensionCacheStore::over_limit_insertions`** (#3233, #3311): a cumulative
  count of insertions dropped because the entry alone exceeded the byte limit.

- **Zero-copy CUDA DLPack import** (#3318): `CudaEngine::import_dlpack` and
  `import_dlpack_typed` accept compact column-major DLPack 1.x tensors with
  explicit producer readiness and return a read-only tensor and `ForeignLease`.
- **NUMA-local CPU engines** (#3288): `CpuEngine::per_numa_node` constructs
  pinned engines and reports reservation failures rather than falling back.
- **Fallible CPU engine construction** (#3290): use `CpuEngine::try_new` to
  handle team reservation failures; `new` now warns on serial fallback.
- **Compact Householder application** (#3217): CPU `HouseholderQr::apply_q_left`
  applies thin `Q` to a block without materializing it.
- **Prepared memory accounting** (#3315): `Prepared::retained_bytes` includes
  shared program and specialization state; the derivative cache counts shared
  graphs and programs once.
- **Per-op AD residual masks** (#3281): extensions can declare residual masks
  based on the operation payload.
- **Reusable XLA executables** (#3330): with `pjrt`, `XlaExecutor::compile` and
  `compile_compiled` return an `XlaExecutable` for repeated execution without
  recompilation. NN extension lowering and fusion-report coverage expand.
- **XLA fusion diagnostics** (#3302): `tenferro_xla::kernel_count` counts
  unfused StableHLO ops and estimates kernel counts from optimized HLO.
- **XLA NN primitives** (#3286): lower `Sub`, NaN-propagating `Maximum`, and
  `ReduceMax` to StableHLO.

### Changed

- **Softmax family in trace and AD** (#3327): softmax, log-softmax and their
  masked forms record one semantic node and one first-order VJP node, using
  fused CPU row kernels. Masked cotangents do not contribute to the gradient;
  StableHLO lowering supports the unmasked forms and their VJP.
- **Normalization in trace and AD** (#3331): layer norm and RMS norm record
  semantic nodes with saved row statistics and use fused CPU forward and VJP
  kernels. CPU kernels parallelize long rows and parameter gradients with
  bitwise invariance across thread counts, though last bits may differ from
  the previous release.
- **Eager JVP cache** (#3310): tracked whole-journal JVP reuses compiled and
  prepared derivatives, with separate JVP and VJP cache statistics.
- **Faster linear algebra** (#3299, #3257): small square CUDA SVD batches use
  `gesvdjBatched`; the concrete CPU matrix 2-norm uses values-only SVD.
- **CPU GEMM replay** (#3287): the L1 direct path calls faer's
  `matmul_with_conj` directly.
- **Sampled contractions** (#3214): skewed CPU eager einsum contractions use
  bucketing before the einsum crate moves out of this workspace (#3316).
- **Dependency updates** (#3333, #3323, #3291): align `strided-*` to `0.19.2`,
  use registry `tlinalg-gpu` `0.1.2`, and wire the ROCm feature to registry
  `t4a-hip-runtime` `0.1.0`.
- **An over-limit extension cache entry no longer evicts other entries**
  (#3233, #3311), with default or configured limits: an entry that alone exceeds
  the byte limit is dropped at insertion. Other entries stay, as does a previous
  entry under the same key. Before, the insertion evicted every other entry and
  then itself. The `evictions` statistic still counts the dropped insertion.

- **XLA `reduce_max` rejects an empty reduced axis** (#3330): lowering in
  `tenferro-xla` now returns `InvalidArgument`, matching the CPU backend,
  instead of yielding `-inf`. A zero-length kept axis is still supported,
  as is softmax over an empty axis.

### Fixed

- Extension cache insertion samples dynamic retained bytes only once (#3314).
- XLA float constants parse and round-trip exactly (#3322).
- CUDA declines malformed elementwise region arities before allocating (#3289).
- CPU random ops reject disabled f32/c32 dtypes before reading the key; CI now
  blocks on the strided/tcontract dtype-symbol scan (#3209).

### Documentation and validation

- Document the shared eager derivative-program representation (#3282), fix Git
  maintenance interference in the docs reachability check (#3319), and remove
  the orphaned TBLIS lockfile (#3296).
- Use fixed PyTorch replay tolerances and broaden CPU solve oracle coverage
  across sizes and conditioning (#3305, #3304).
- Regenerate the GPU test partition, select archive packages from the checked-out
  ref, and report failing tests and log tails on a red GPU gate (#3309, #3306,
  #3283). Tighten GPU evidence requirements and handle authorization errors
  (#3326, #3325).
- Verify the verdict author's permission and use the newest verdict at the
  head; retry transient GitHub errors and skip empty queued runs in the
  edit-noop gate (#3328, #3321, #3313, #3298).

## [0.16.0] - 2026-12-21

### Breaking changes

- **Host tensor storage uses `hostbuf::Buffer`** (#3204, #3253):
  `tenferro_tensor::StorageBuffer::Host` now carries
  `tenferro_tensor::HostBuffer<T>` (re-export of `hostbuf::Buffer<T>`).
  `HostBufferRecycler`, weak recycler slots, and
  `TypedTensor::from_vec_col_major_with_recycler` are removed, and the CPU
  `BufferPool` is backed by one `hostbuf` pool per owner.
- **Eager derivatives inside `no_grad` are value-only** (#3235, #3262, #3270):
  every present result of `grad`, `vjp`, `jvp`, and their `*_optional` forms
  inside `EagerRuntime::no_grad` now returns `tracks_grad() == false` across
  every route; `backward`/`backward_with` still accumulate into leaf gradient
  slots.
- **Writes into read-only storage now fail with `ReadOnlyStorage`**
  (#3199, #3272): writing into a destination backed by read-only storage now
  fails with `tenferro_tensor::Error::ReadOnlyStorage` or
  `tenferro_tensor::HostAccessError::ReadOnlyStorage` instead of proceeding.

### Added

- **Active `SemanticExtensionRuleSet` on extension AD rule requests**
  (#3231, #3199, #3263): `SemanticLinearizeRequest::rule_set`,
  `SemanticLinearTransposeRequest::rule_set`, and
  `SemanticPrimalVjpRequest::rule_set` expose the surrounding transform's
  active rule set for sub-program differentiation and transposition.
- **Shared read-only write admission and zero-copy eager CUDA retention**
  (#3199, #3272, #3277): `BackendStorage::is_read_only`,
  `Error::read_only_storage`, `TensorWrite::is_read_only`, and
  `TensorWrite::ensure_writable` gate writes into read-only storage; eager AD
  retains compact same-runtime CUDA leaves and residuals as pooled descriptor
  views without copying.
- **Fused CUDA `AbsSum` reduction on `t4a-cuda-kernels` 0.7.0** (#3158, #3258):
  the workspace pins `t4a-cuda-kernels = "=0.7.0"` (ABI 19) and routes
  `TensorReduction::reduce_abs_sum_read` to the fused `ReduceOp::AbsSum`
  kernel.

### Changed

- **Per-variant recorded eager `grad`/`vjp`/`jvp`** (#3235, #3262, #3271,
  #3273): outside `no_grad`, functional eager derivatives share per-variant
  planning with `backward`/`no_grad` JVP and record derived semantic operations
  as ordinary eager nodes.
- **Per-runtime-epoch caching of prepared immediate extension executors**
  (#3182, #3265) in `tenferro-ad`.
- **Exclusive `threadteam` tokens on `CpuEngine` and `threadteam` 0.7.4**
  (#3267, #3260).

### Fixed

- **A one-instruction fusible body runs per instruction when standalone**
  (#3182, D4 of #3181, #3256): `tenferro_runtime::extension::execute_fusible_body`
  no longer hands a one-op body to the fused executor, which (strided-fused
  0.18) replays a lone `exp`/`log`/`sin`/`cos`/`tanh`/`expm1` with a scalar
  kernel 1 ulp away from the `elem-simd-math` kernel the same op uses inside
  a spliced region. The standalone kernel is now bit-identical to the splice
  for these ops, as a one-instruction planned region already was.
- **Known residual: one-instruction `Log1p` body** (#3182): a standalone
  one-op `Log1p` body uses the core `elem-simd-math` per-op `log1p` kernel,
  whereas a `Log1p` spliced into a fused plan (`>= 2` ops) uses the fused
  scalar `f64::ln_1p` path and may differ by 1 ulp. This is an upstream
  strided-fused residual, outside the bit-identity guarantee, which covers
  `exp`/`log`/`sin`/`cos`/`tanh`/`expm1`.
- **Extension op payload matching in residual audit** (#3274) in `tenferro-ad`.

## [0.15.1]

- ROCm/HIP support is not in the published crates (it was never in a crates.io
  release) and will return in a minor release once the HIP runtime is published
  on crates.io.

## [0.15.0] - 2026-12-18

### Breaking changes

- **`TensorRandom` joins the `TensorBackendOps` supertraits** (#2714, #3205). A
  backend that implements `TensorBackendOps` must also implement
  `tenferro_tensor::TensorRandom`; every method has a default that reports the
  operation unsupported, so a backend without counter-based random number
  generation only adds an empty `impl`. `tenferro-core-ops` re-exports
  `RngAlgorithm` (`Philox4x32_10`, `Threefry2x32_20`).
- **Activations are core semantic ops** (#3138 Step 2, #3144): `Engine::fused_activation_read`
  is removed (use `TensorAnalytic::activation_read`), and an activation on a
  dtype other than `F32`/`F64` is refused with `UnsupportedDType` at the
  backend instead of falling back to the composite.

### Changed

- **`norm` over no axes returns the elementwise modulus** (#2636 item 2):
  `norm(x, dim=[])` used to return `x` copied, so a negative entry stayed
  negative and a complex input came back complex. It now returns `|x|` with the
  shape unchanged and a real dtype for a complex input; `ord = 0` over no axes
  returns `|x|` too, and the operand stays on its device.
- **1- and infinity-order matrix norms fold `|x|` into the axis sum** (#3158,
  #2636 item 3): `norm_with` with two leading matrix axes and `NormOrd::P(1.0)` /
  `NormOrd::P(-1.0)` / `NormOrd::Inf` / `NormOrd::NegInf` now calls the new
  `TensorReduction::reduce_abs_sum_read` hook on the direct path. The CPU
  backend computes the axis absolute sum in one pass without an `n²`
  absolute-value temporary; `C32`/`C64` produce real `F32`/`F64`. Backends
  without the hook keep the `abs_read` + `reduce_sum` fallback; the CUDA fused
  route on the pinned `t4a-cuda-kernels` 0.5.1 is a follow-up (#3158), and the
  eager and traced composites are unchanged.
- **CUDA compact-Householder QR projection** (#3110): forward
  `HouseholderQr::q_columns` now applies only the leading `min(k, end)`
  Householder reflectors (sizing explicit `V`, `Xlarft`, and the three cuBLAS
  GEMMs to `min(k, end)` while keeping all `k` reflectors on the adjoint/append
  path and skipping throwaway `R` extraction for `PositiveDiagonal` on empty or
  complement-only column ranges), and `HouseholderQr::r` extracts `R` directly
  from the packed state via `linalg_extract_r` instead of slicing into a
  temporary matrix before `triu`.
- **CUDA: an ignored `TENFERRO_CUDA_POOL_RELEASE_MIB` now warns** (#3030): the
  variable sets only the `CUmemoryPool` allocator's idle-memory budget, so under
  the default `vmm` caching allocator it does nothing. Opening a CUDA runtime
  under `vmm` with it set now prints one warning per process on stderr, naming
  `TENFERRO_CUDA_ALLOCATOR=pool` as the allocator that honours it. The [CUDA
  memory-sharing guide](docs/guides/devices-and-gpu.md#sharing-a-device-or-alternating-with-torch)
  gains a section on taking turns with torch: `trim_pool(0)` after tenferro's
  work and `torch.cuda.empty_cache()` after torch's, what the trim costs, and
  why `pool` alone is no substitute on a 32 GB card.
- **Tracked eager op and capability dispatch overhead cut** (#3145, #3146,
  #3147, #3156): O(1) capability lookup and width-1 team bypass, tracked eager
  op allocations reduced to 2, O(1) registry prune, and External dtypes keep
  their capability scan. CUDA gather/axpby kernels are specialized for the
  single-axis and by-value cases (#3153).
- **The CPU stack lock pins refresh** (#3207): `tcontract-kernel` 0.18.1 and
  `t4a-private-gemm-x86` 0.1.33; `scripts/stack-version-exceptions.toml` and the
  extension-authoring fixture lock are refreshed.
- **ROCm engine skeleton** (#3013 slice 1, #3224): `tenferro-gpu` gains the
  additive `rocm` feature and `src/rocm/` with device discovery and selection,
  placement and storage over `t4a-hip-runtime`'s allocation pool, explicit host
  transfers, synchronise, and error classification with OOM mapping. No
  contraction, linalg or FFT dispatch yet; the feature is off by default and no
  ROCm library is linked at build time.

### Added

- **`ExtensionOp::fusible_elementwise_body` and row-executor stages** (#3181
  D4, #3185): an extension can expose its elementwise composition as a core
  `ElementwiseFusionPlan`, which the native planner may splice into an adjacent
  elementwise region instead of dispatching the extension as its own command.
  `tenferro_runtime::extension::execute_fusible_body` runs the standalone body
  through the same constructor, and the native planner selects elementwise
  prologue/epilogue stages for row instructions (`select_row_stages`). The
  default `None` keeps existing extensions as single-instruction boundaries.
- **Core counter-based random primitives** (#2714 step 3, #3205): `rng_split`,
  `rng_fold_in`, `rng_uniform`, `rng_normal` and `rng_integer` are available
  through the core op catalog and `tenferro-cpu` with Philox4x32-10 by default
  and Threefry2x32-20 by attribute. A key is a read-only `I32[2]` tensor, so
  the same key and counter range regenerate the same samples regardless of
  thread count or chunking. The CUDA capability table refuses them until device
  kernels land.
- **Activations are core semantic ops** (#3138 Step 2, #3144): `sigmoid`, `silu`,
  `softplus`, `gelu` and `gelu_tanh` are each one `PrimitiveOpKind` with a
  `ResidualSpec` and analytic JVP/VJP rules. The direct API, eager (tracked
  and untracked) and traced programs all reach the new backend method
  `TensorAnalytic::activation_read(op, input)`. On CPU it runs the
  `elem-simd-math` kernels, which is no longer an optional dependency of
  `tenferro-cpu`; on CUDA the activation rows stay in the surrounding
  elementwise region. StableHLO lowers `sigmoid`, `silu` and `gelu_tanh` and
  refuses `softplus` and `gelu`; traced activations accept symbolic shapes.
- **CUDA in-place C2C FFT** (#3025): `FftExecutor::{fftn,ifftn,fft,ifft}_in_place`
  accept a `CudaEngine` and a compact C32/C64 buffer of its runtime, an owned
  `Tensor` or a borrowed `TensorWrite` view (only its
  `offset..offset + n_elements` span is touched). Every selected axis runs as
  strided cuFFT calls on the caller's buffer, so no grid-sized tensor is
  allocated. Batched transforms are split to keep the cuFFT work area within
  256 MiB, and one line that alone exceeds it is refused before anything is
  written; a single transform that covers the whole buffer is exempt. In-place
  plans are charged to the engine's extension cache with an estimate of the
  tables cuFFT keeps on the device, and a plan that alone exceeds the cache's
  byte limit is not retained. Host and foreign-runtime buffers are refused,
  never transferred. R2R and DHT stay CPU-only. Adds
  `cuda::raw::Session::tensor_write` (exception E34).
- **`CudaRuntime::memory_info()` reports device and runtime memory** (#3125): it
  returns a `#[non_exhaustive]` `CudaMemoryInfo` with device-wide
  `device_free_bytes` and `device_total_bytes` from `cuMemGetInfo`, and this
  runtime's `live_bytes`, `pool_used_bytes` and `pool_reserved_bytes`. The
  figures are a snapshot: the free figure covers the whole device, including
  other processes and runtimes, and is not "available memory".
  `CudaRuntime::stats()` is unchanged.
- **Typed out-of-memory error** (#3126): `ErrorKind::OutOfMemory` is new, and so
  are `tenferro_tensor::Error::OutOfMemory { op, bytes, source }`,
  `Error::out_of_memory` and `Error::requested_bytes()`. `tenferro-gpu` maps a
  `t4a_cuda_runtime::Error::OutOfMemory` to it wherever it wraps a t4a failure,
  with the requested size and the t4a error kept as the source.
  `tenferro_runtime::Error::kind()` forwards it through `TensorRuntime`.
- **`tenferro-hdf5` reads and writes hyperslabs** (#2654):
  `create_dataset` / `create_dataset_dtype` create a schema-tagged dataset of a
  given shape and dtype without data (optional chunking, deflate and shuffle
  through `CreateOptions`); `write_hyperslab` / `write_hyperslab_tensor` write a
  tensor into the box at a column-major `offset`; `read_hyperslab` /
  `read_hyperslab_tensor` read a box into a new tensor with one payload
  allocation, and `read_hyperslab_into` reads into a caller's compact host view
  without allocating. Offsets and counts are reversed for HDF5 like the
  extents. New errors `HyperslabOutOfBounds` and `HyperslabRankMismatch`.
- **Public extension-authoring APIs** (#3208): targeted extension execution and
  in-place admission through `tenferro_ad` / `tenferro_runtime`, the `api_ops!`
  registry surface through the runtime extension API, and a closed
  `EagerExtensionBackendKind` with error mapping kept off the coverage floor.

### Fixed

- **`full_piv_lu_read` returns a real `parity` tensor for `C32`/`C64` host
  views** (#3175): the borrowed-view route now converts `parity` through the same
  `f32`/`f64` conversion as the owned route, as `LinalgBackend::full_piv_lu`
  requires. Typed `Complex32`/`Complex64` `full_piv_lu` calls now succeed
  instead of returning `Unsupported`.
- **`EighOptions::batch_policy(RequireBatched)` now returns a typed
  `IntegerOverflow` error** (#3196) when the operand's trailing batch extents
  multiply past `usize`. `reject_required_batched` used an unchecked `product`,
  so a legal zero-extent tensor with large trailing extents panicked in debug
  builds and wrapped to a zero batch in release; it now uses checked
  multiplication and returns `Error::Validation` with
  `ValidationError::IntegerOverflow` before the provider's rank validation.
- **Warmed length-one CPU FFT calls no longer allocate** (#3120). Lane scratch
  of exactly one element was dropped by the engine's buffer pool on release and
  allocated again on every call. This affected C2C, R2C, C2R and DCT/DST
  `_into` calls and strided C2C in-place calls with FFTW, and, with RustFFT, R2C
  and C2R `_into` calls plus the C2C calls for which the host's RustFFT planner
  needs one element. Results are unchanged.
- **Eager softmax validates its runtime before the fast path** (#3141), and
  **sampled einsum lanes use a zero column for padded lanes** (#3229). Zero-dim
  validation and the pool planner tracking overhead are corrected (#3132,
  #3136).

## [0.14.0] - 2026-12-14

### Breaking changes

- **Single `EagerSession::full` with the `#2701` fast path** (#2948): removes
  `composite_constant` / `composite_filled` and the linalg scalar helpers; adds
  `ContractionScalar::from_f64`.
- **Layering and ownership cleanup across `tenferro-runtime`, `tenferro-tensor`,
  and operation crates** (#2949, #2961):
  - `InputSignature::from_reads` returns `Result<Self, InputSignatureError>` and
    `SpecializationRequirements::project` returns
    `Result<SpecializationProjection, SpecializationError>`.
  - `HostReadGuard::as_view` is removed; construct rank-1 host views with
    `TypedTensorView::from_slice`.
  - `TensorScalar::{into_default_scalars, default_scalars_slice,
    default_scalars_slice_mut, from_default_scalars}` are removed in favor of
    `DefaultScalars` methods.
  - `AllocationGroup::{from_tensors, append_tensor, take_tensor, into_tensor,
    into_tensor_with_layout, read_view, read_views}` are removed in favor of
    `Tensor` / `TensorRead` constructors.
  - `Tensor::index_select` and `Tensor::stack` move to
    `tenferro_tensor::backend::{index_select, stack}` free functions.
- **`GraphCompiler::compile(outputs, inputs)` is the single `TracedTensor`
  compile entry point** (#2962): replaces the other compile overloads and
  removes the input-spec path.
- **`LinalgBackend` and `FftBackend` / `FftExecutionCache` move to `provider`
  modules** (#3017, #3020): import `tenferro_linalg::provider::LinalgBackend`
  and `tenferro_fft::provider::{FftBackend, FftExecutionCache}`.
- **`CudaRuntime::stats` returns `Result<t4a_cuda_runtime::Stats>` and fails
  fast inside a raw scope** (#3065, #3084): calling `stats()` or re-entering
  `with_raw` from inside `CudaEngine::with_raw` on the same runtime and thread
  returns `Error::RuntimeState` instead of deadlocking.
- **Consolidated backend trait owned/`_read` twins in `tenferro_tensor::backend`** (#2223, #3113):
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

### Changed

- **CUDA coalescing VMM caching allocator (`vmm`) is now the default** (#3085,
  #3031, #3081, #3030): `TENFERRO_CUDA_ALLOCATOR` unset, empty, or
  whitespace-only defaults to `t4a_cuda_runtime::CachingAllocator` (sharing one
  allocator across tensor storage, cuTENSOR workspaces, and raw-scope scratch)
  with a one-warning fallback to `CUmemoryPool` on VMM-less devices; explicit
  `vmm` requires VMM without downgrade; explicit `pool` restores `CUmemoryPool`;
  unknown values fail loudly at runtime initialization. Under `vmm`,
  `trim_pool(0)` releases idle cached pages via `empty_cache()` and
  `trim_pool(keep_bytes > 0)` returns `CudaDeviceError::Initialization`. When
  sharing a process with PyTorch, drop unused buffers and call
  `engine.runtime().trim_pool(0)?` or opt out with
  `TENFERRO_CUDA_ALLOCATOR=pool`.
  - Recorded on the A100 acceptance run at `f586b9efa` (`n30m14` `complex64`), not re-measured since: peak 27,073 MiB (14 MiB idle; gate 29,184 MiB), steady runs 2/3 0.719/0.715 s (gate 0.92 s), 0.81× torch native, fidelity within 1e-12.
- **Largest-first cuTENSOR workspace/output allocation order** (#3085, #3096,
  #3030; `968134436`): `workspace::run_with_workspace_and_output` allocates
  largest-first — output first when `workspace_bytes <= output_bytes`, workspace
  first otherwise — fixing the allocation-order defect where borrowing a small
  transient workspace ahead of a larger long-lived output fragmented the free
  gap before the output was placed.
- **Swapped exact-output binary dot shortcut avoids post-contraction
  `transpose_read`** (#3085, #3030; `f586b9efa`): `BinaryDotOperandOrder::Swapped`
  is accepted in `binary_dot_shortcut_plan`,
  `ConcreteEinsumPlan::binary_dot_shortcut`, and `binary_contract` when the
  output labels are `[rhs_free..., lhs_free..., batch...]` with matching dtypes,
  so swapped-order contractions no longer go through a full-size
  `transpose_read`.
- **Drop per-call locks and key builds from eager `dot_general_read_into`** (#2964).
- **L1 contraction plan table for `f32`/`c32` and zero-copy `matrix_norm` on
  identity axes** (#2979).
- **Pass `ValidatedDotGeneral` directly into `dot_into`** (#2982).
- **Tiled layout-taking CUDA kernels for transposed elementwise reads** (#2984).
- **Matrix 2-norm borrows compact host matrices instead of copying** (#2992).
- **Rank>8 GPU reductions allocate partials only for split plans and write an
  uninitialized destination** (#2994, #2996).
- **Borrow cuTENSOR contraction workspace per call sized to
  `CUTENSOR_PLAN_REQUIRED_WORKSPACE`** (#3010, #3032).
- **Route CUDA vendor permutation by descriptor `MAX_RANK` instead of rank 24** (#3019).
- **Pre-validated light engine entry for `Runtime::run_direct`** (#3044).
- **Skip thread-team token acquisition on serial `DotL1` hits and cover
  `SmallGemm::Kernel`** (#3064).
- **Remove unpooled host copies in `jvp_by_variants` / `clone_host_tensor_read`
  and cut untracked eager per-call host allocations from 7–9 to 1** (#3066, #3104).
- **Execute contiguous in-place CPU C2C FFTs directly on caller lines** (#3088).

### Added

- **Core elementwise `erfc` and `xlogy` primitives** (#2692, #3099): added
  `PrimitiveOpKind::Erfc` and `PrimitiveOpKind::Xlogy` across the op catalog,
  runtime IR, light kernels, `CoreOps` concrete surface, `TracedTensor`, and
  `EagerSession` for real `F32`/`F64` tensors, with CPU `elem-simd-math`
  vectorized kernels, scalar fallbacks, and JVP/VJP rules (CUDA/Metal and
  StableHLO report both as unsupported).
- **Uninitialized raw CUDA session allocations: `Session::alloc_output_uninit`,
  `Session::alloc_bytes_uninit`, and `UninitOutput`** (#3065, #3084): backed by
  `t4a-cuda-runtime =0.1.2` via `RawScope::alloc_uninit` / `register_uninit` so
  callers that fully overwrite outputs avoid `cuMemsetD8Async`.
- **Per-dtype CUDA `SvdDriver::Auto` heuristic and explicit `SvdDriver::Fast`
  variant** (#3057, #3060): selects `gesvdj` for `max(m, n) <= 512` (`f64`) and
  `<= 64` (`f32`), and `gesvd` above those ceilings and for `c64`/`c32`;
  `SvdDriver::Fast` opts into `gesvdj` up to `1536` (`f64`) and `2048` (`f32`).
- **Prepared CPU extension destinations** (#2746, #2936):
  `Runtime::prepare_extension_destination`, `Runtime::run_extension_into`, and
  `ExecutionEngine::is_broken`.
- **`tenferro-hdf5` publishable on crates.io** (#2963): switches to crates.io
  `hdf5-rt 0.1` with publish metadata, README, and licenses.
- **Generated correctness matrix (`docs/reference/correctness-matrix.md`)** (#2965).
- **Scaled Euclidean `Engine::norm_read` backend hook** (#2976).
- **CUDA per-step live-bytes (`TENFERRO_CUDA_LIVE_TRACE=1`) and device-pool
  retention (`TENFERRO_CUDA_POOL_TRACE=1`) traces** (#2999, #3011).
- **Real-to-real (DCT/DST I–IV) and Hartley (DHT) transforms in `tenferro-fft`** (#3022).
- **Borrowed in-place CPU C2C FFT (`FftExecutor::{fftn_in_place, ifftn_in_place,
  fft_in_place, ifft_in_place}`)** (#3026).
- **Borrowed in-place CPU DCT/DST/DHT (`FftExecutor::{r2r_in_place,
  dht_in_place}`)** (#3114).
- **Public FFTW provider inspection and `fftw_plan_r2r_1d` R2R/DHT backend** (#3046, #3047).
- **`tenferro_gpu::cuda::raw::Session::module` with explicit `--fmad` and shared
  artifact cache** (#3037).
- **Single-launch fused CUDA activations (`sigmoid`, `silu`, `gelu`,
  `gelu_tanh`)** (#3045).
- **Documented public extension APIs** (#3101, #3103, #3106, #3116):
  `tenferro_runtime::{PreparedOperationExecutor, PreparedOperationExecutorHandle}`,
  `tenferro_cpu::{validate_cpu_host_read, validate_cpu_host_write,
  with_cpu_engine, CpuEngine::uninit_output}`,
  `tenferro_gpu::cuda::{upload_tensor, download_tensor}`, and
  `tenferro_tensor::backend::{read_owned_tensor, accumulate_dot_result_into}`,
  migrating extension crates off `tenferro_cpu::linalg_interop`.

### Fixed

- **Expect the `strided-*` 0.18 train in `scripts/check-stack-versions.py`** (#2940).
- **Prevent `norm_sqr` overflow in complex canonical-pivot gauge** (#2955).
- **Migrate `destination_stencil::prepare_seeded` to
  `GraphCompiler::compile(outputs, inputs)`** (#2978).
- **Accurate complex `expm1` and `log1p` on CPU for small arguments** (#2989).
- **Trace PJRT and XLA tool test inputs with concrete shapes** (#2995).
- **Use checked shape arithmetic in `rocm_contract::contract`** (#3038).
- **Lower CUDA `f32` `SvdDriver::Auto` `gesvdj` ceiling to 64 and document
  `SvdDriver::Polar` limits** (#3060).
- **Stop charging CUDA raw-session device scratch against
  `Config::pending_host_budget`** (#3095).

### Dependency moves

- **`elem-simd-math` 0.1.3** with a `log1p` boundary regression test (#2944).
- **`t4a-cuda-kernels` `=0.5.1`** (crates.io; ABI 17, `MAX_RANK` 25, tiled
  layout-taking elementwise entries) (#3021).
- **CPU stack moves to the `colmat` 0.36 train** (#3069, #3086): `colmat`
  0.34.0 → 0.36.0, `tcontract-exec` 0.15.0 → 0.17.0, `tlinalg` 0.14.0 → 0.16.0,
  `cpueinsum` 0.16.0 → 0.20.0 (transitive `tcontract` 0.19.0 → 0.22.0,
  `threadteam` 0.6.0 → 0.6.1).
- **Lock `t4a-private-gemm-x86` 0.1.31** (clean upper vector state) (#3080).
- **`t4a-cuda-runtime` `=0.1.2`** (crates.io, replacing the `=0.1.1` git pin) (#3084).

### Internal

- **Ratchet guards against twin APIs and new public names outside the grammar** (#2957, #3020).
- **Weekly crates.io stack-version lag check and stale git-pin exception checks** (#2997, #3000, #3001).
- **Dispatchable ROCm `gfx1150` device test lane** (#3018).
- **GPU fused-region bit-identity (`--fmad=false`), warm JVP allocation guards,
  and Gristmill MP3 determinism / F-035 replay tests** (#3012, #3097, #3102, #3115).
- **CI, RunPod member-fork authorization, verdict-at-head commit status, and
  CUDA test partition updates** (#2904, #2959, #2960, #2966, #2983, #3006,
  #3008, #3024, #3051, #3054, #3068, #3072, #3074, #3075, #3079, #3090, #3092,
  #3105).
- **Docs, worklogs, DLPack design doc, and serial-engine guidance** (#2954,
  #2958, #2969, #2987, #2990, #3004, #3071).

## [0.13.0] - 2026-12-05

### Breaking changes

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
