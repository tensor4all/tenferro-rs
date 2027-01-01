# tenferro-rs Crate Architecture

**Repo:** tenferro-rs
**Parent:** `../index.md`
**Related:** `computegraph.md`, `primitive-ad.md`, `semantic-ad.md`,
`../spec/backend-contract.md`, `../spec/primitive-catalog.md`,
`../spec/extension-op.md`

---

## I. Purpose

This document records the current workspace crate split and dependency
boundaries. The workspace intentionally has no root `tenferro` facade crate:
users import the crates that own the layer or operation family they need.

The design goal is to keep these concerns separate:

- rank/layout and scalar metadata
- concrete runtime tensors and backend traits
- CPU/GPU backend implementations
- traced graph construction and execution
- eager and traced AD APIs
- experimental XLA/PJRT lowering for static traced programs
- first-class operation families such as einsum, linalg, and FFT
- internal graph operation vocabulary and primitive metadata

![tenferro-rs architecture overview](../assets/tenferro-architecture.svg)

The overview diagram focuses on the native CPU/GPU runtime and extension
stack. `tenferro-xla` is a peer executor over compiled static programs, not an
`Engine` inside that stack.

## II. Current Workspace Crates

| Crate | Role |
|---|---|
| `tenferro-tensor-core` | Rank/layout metadata, dtype tags, scalar promotion facts, and layout validation; no tensor-storage family |
| `tenferro-tensor` | Runtime `TypedTensor<T, R, D>` (`Host`/`Gpu`/`Dynamic`) and `Tensor` values, typed views, the host container (`HostTensor`, `DefaultScalars`, `ScalarSet`, `ErasedHostTensor`), backend traits, and backend-independent contracts |
| `tenferro-cpu` | `CpuEngine` (the caller-held CPU engine and its thread pool), CPU provider selection, thread policy, public resource-pool controls, and the CPU runtime-registration preparation/execution adapter |
| `tenferro-cpu-basic` | Shared CPU buffer pool, full-overwrite destination guard, and host strided-storage adapters used by CPU kernel families |
| `tenferro-cpu-fused` | Internal CPU runtime-DAG fused elementwise adapter; delegates traversal to the fused strided kernel |
| `tenferro-gpu` | CUDA backend and GPU transfer helpers |
| `tenferro-runtime` | Concrete tensor helpers, traced tensors, graph compilation/execution, immutable runtime snapshots, preparation SPI/cache substrate, runtime-owned compiled-graph execution, scheduled-graph staging, extension runtime registration, and extension cache storage |
| `tenferro-xla` | Experimental StableHLO lowering and runtime-loaded PJRT plugin support for static-shaped traced programs |
| `tenferro-ad` | Eager runtime, eager tensors, and traced AD extension traits |
| `tenferro-linalg` | Linear algebra traced APIs, eager helpers, extension runtime, and optional linalg AD rules |
| `tenferro-one-route-fft` | Stage 1 of the [one-route redesign](../design/one-route.md): the C2C FFT op and its CPU overhead harness; unpublished |
| `tenferro-one-route-linalg` | Stage 2 of the [one-route redesign](../design/one-route.md): SVD, `eigh`, QR and its Householder state, LU, Cholesky, the solves, determinant, inverse, pseudoinverse, least squares, norms and outer product on the host, through `tlinalg`; unpublished |
| `tenferro-ops` | Stage 2 of the one-route redesign: `Map` elementwise/analytic/scalar operations, checked/explicit dtype conversions, `DotGeneral`/`MatMul` contractions, reductions, softmax, row normalization, structural/shape operations, indexing, dynamic-extent and counter-based random operations; unpublished |
| `tenferro-route-ad` | Stage 3 of the one-route redesign: automatic differentiation for the new core; placeholder in O1, filled by O2/O3; unpublished |
| `tenferro-mpi` | Optional blocking point-to-point MPI transport adapter; `default = []`, with mutually exclusive `system` and `runtime` backends |
| `tenferro-mpi-capi` | C entry points (cdylib) that attach `tenferro-mpi`'s transport to a communicator a host (MPI.jl, mpi4py) already owns, through native MPI handles; unpublished |
| `tenferro-hdf5` | Optional HDF5 payload adapter behind the `hdf5` feature; published on crates.io at 0.19.0 |
| `tenferro-core-ops` | Internal core primitive operation catalog used by graph, runtime, and backend dispatch |
| `tenferro-internal-cpu-kernels` | Internal ordinary dtype-dispatch CPU kernels, pool-aware one-shot read-into replay, and scalar-agnostic caller-destination entry points |
| `tenferro-internal-ops` | Graph op and shared primitive-rule vocabulary |
| `tenferro-internal-extension-macros` | Procedural macros for extension-op registration |
| `cbrng` | Counter-based random number algorithms (`CounterRng`, Philox4x32-10, Threefry2x32-20), key derivation, and the bit-reproducible sample transforms with their own `log` and `sincospi`; no dependencies |

The public user-facing crates are `tenferro-tensor-core`, `tenferro-tensor`,
`tenferro-cpu`, `tenferro-gpu`, `tenferro-runtime`, `tenferro-ad`,
`tenferro-xla`, `tenferro-linalg`, and the
optional `tenferro-mpi` adapter. Crates with
`internal` in their name are
implementation crates and should not be presented as user-facing API surfaces.

Operation families outside the core (`tenferro-linalg`, `ext/*`, and the
crates of [tensor4all/tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs)) take the `autodiff` and `cuda` capabilities from the
public crates: `tenferro-ad` owns both names, so an extension declares
`autodiff = ["tenferro-ad/autodiff"]` and reaches CUDA through
`tenferro-gpu/cuda` and `tenferro-ad/cuda`. (`tenferro-linalg` alone also has an additive
`rocm` feature that loads `tlinalg-gpu`'s ROCm provider at run time; it carries no engine.) No extension forwards a feature of a
`tenferro-internal-*` crate; `scripts/check-crate-boundaries.py` checks that, and
the same script owns the extension-crate boundary rules. `tenferro-runtime`
declares no feature at all, because AD must not cross its boundary
(`scripts/check-ad-boundaries.py`).

### External CPU numeric dependencies

`tenferro-cpu` does not depend on `tblis-ffi` or `t4a-tblis-src`, and it has no
tcontract or linalg dependency of its own. CPU `dot_general`, grouped GEMM, and
N-ary concrete einsum delegate to `cpueinsum` (which uses tcontract internally),
and CPU linalg delegates to the extracted `tlinalg` crate.
The former external-provider example crates (`ext/tenferro-cpu-tblis`,
`ext/tenferro-cpu-tprims`) and `third_party/t4a-tblis-src` were removed by
#2004 with the runtime provider machinery.
`tenferro-linalg` takes its built-in CPU kernels from the extracted `tlinalg`
(faer-backed) crate of the tlinalg-rs workspace. The CPU numeric dependencies
(`cpueinsum`, `tcontract-exec`, and `tlinalg`) use registry version requirements
in the root `Cargo.toml`; the committed `Cargo.lock` records the resolved
versions, not git revision pins. This is the whole CPU stack: there is no
vendor BLAS/LAPACK provider and no backend feature that could select one.

## III. Layering

```text
Layer 4: tenferro-ad
         eager runtime, eager tensors, traced AD extension traits

Layer 3: tenferro-runtime
         concrete tensor helpers, traced tensors, graph compilation/execution,
         extension runtime registration, extension cache storage

         tenferro-xla
         experimental StableHLO/PJRT peer executor for static programs

         tenferro-linalg
         first-class operation-family crate

Layer 2: tenferro-tensor
         runtime TypedTensor<T, R>/Tensor values, typed views,
         backend traits, backend-independent contracts

         tenferro-cpu
         caller-held CPU engine and its pool

         tenferro-cpu-basic
         shared CPU pool, overwrite guard and host strided adapters

         tenferro-internal-cpu-kernels
         ordinary dtype-dispatch and read-into kernels

         tenferro-cpu-fused
         runtime-DAG fused elementwise adapter

         tenferro-gpu
         CUDA backend and GPU transfer helpers

Layer 1: tenferro-tensor-core
         rank/layout metadata, dtype tags, scalar tags
         and promotion facts, layout validation

Internal: tenferro-core-ops
          core primitive operation catalog

          tenferro-internal-ops
          graph op and shared primitive-rule vocabulary

          tenferro-internal-extension-macros
          extension-op registration macros

          cbrng
          counter-based random number algorithms and sample transforms
```

## IV. Dependency Direction

The dependency direction is deliberately one-way. Arrows below mean
"depends on". The CPU-to-runtime line records the implemented runtime
registration adapters: Phase 4 preparation metadata and the Phase 5
runtime-owned execution bridge. It is not a runtime-to-CPU dependency.
`tenferro-cpu` also has an optional dependency on `tenferro-cpu-fused`, enabled by
its `fused` feature (default `full`), and `tenferro-gpu` one on `tenferro-core`,
enabled by its `cuda` feature. The diagram lists production dependencies that are
always linked:

```text
tenferro-tensor           -> tenferro-tensor-core, tenferro-core-ops
tenferro-cpu-basic        -> tenferro-tensor, strided-basic
tenferro-internal-cpu-kernels
                           -> tenferro-tensor, tenferro-tensor-core,
                              tenferro-cpu-basic, strided-kernel
tenferro-cpu-fused        -> tenferro-tensor, tenferro-cpu-basic,
                              strided-basic, strided-fused
tenferro-cpu              -> tenferro-runtime
tenferro-cpu              -> tenferro-tensor, tenferro-core, tenferro-core-ops,
                              tenferro-cpu-basic,
                              tenferro-internal-cpu-kernels
tenferro-gpu              -> tenferro-tensor, tenferro-core-ops,
                              tenferro-cpu, tenferro-runtime
tenferro-internal-ops     -> tenferro-tensor, tenferro-core-ops,
                              tenferro-internal-extension-macros
tenferro-runtime          -> tenferro-tensor, tenferro-core-ops,
                              tenferro-internal-ops,
                              tenferro-internal-extension-macros
tenferro-xla              -> tenferro-runtime, tenferro-internal-ops,
                              tenferro-tensor
tenferro-ad               -> tenferro-runtime, tenferro-internal-ops,
                              tenferro-tensor, tenferro-cpu,
                              tenferro-internal-extension-macros

tenferro-linalg           -> tenferro-runtime,
                              tenferro-tensor, tenferro-cpu
tenferro-mpi              -> tenferro-tensor
```

That list covers the published crates. The unpublished crates of the one-route
redesign have these dependencies, and `tenferro-one-route-fft` has an optional
one on `tenferro-gpu`, enabled by its `cuda` feature:

```text
tenferro-one-route-fft    -> tenferro-core, tenferro-cpu
tenferro-one-route-linalg -> tenferro-core, tenferro-cpu
tenferro-ops              -> tenferro-core, tenferro-cpu, cbrng,
                              cpueinsum, strided-basic, strided-kernel,
                              strided-nn, strided-view
tenferro-route-ad         -> (no dependencies in stage 3 O1; O2/O3 fill this crate)
```

Additional internal dependencies:

- `tenferro-runtime`, `tenferro-tensor`, `tenferro-gpu`, and
  `tenferro-internal-ops` use `tenferro-core-ops` for primitive metadata.
- The production `tenferro-cpu` to `tenferro-runtime` edge is approved solely
  for engine-registration adapters: direct core preparation capability
  registration, runtime cache-owner registration, and the erased tensor backend
  execution bridge. The preparation/execution substrate is implemented in
  `tenferro-runtime`; any CPU dependency in the opposite direction remains
  dev/test-only and is not a production edge.
- `tenferro-runtime` depends on `tenferro-internal-extension-macros` only to
  re-export the supported out-of-tree authoring macros
  (`tenferro_runtime::extension::define_extension_runtime!` and
  `tenferro_runtime::extension::api_ops!`); the proc-macro crate
  emits runtime paths and does not depend back on `tenferro-runtime`.
- `tenferro-ad` depends on `tenferro-internal-extension-macros` only for the
  `api_ops!` registry of its eager AD, value and leaf entry points (#2602); the
  registry describes inherent `EagerSession` methods and generates no code
  beyond metadata.
- `tenferro-linalg` depends on
  `tenferro-runtime` for extension application and runtime registration, and
  take `api_ops!` from its public `extension` path rather than from the
  proc-macro crate.
- `tenferro-xla` depends on `tenferro-runtime` to read compiled programs and
  owns its own runtime-loaded PJRT boundary. It must not make XLA/PJRT a
  compile-time dependency of `tenferro-runtime`.
- Operation-family AD support depends on `tenferro-ad` only when the crate's
  `autodiff` feature is enabled.
- CUDA support flows through explicit `cuda` features and `tenferro-gpu`.

Rules:

- `tenferro-tensor-core` must remain backend-independent and must not depend on
  GPU, BLAS/LAPACK provider crates, backend buffers, runtime caches, or AD.
- `tenferro-tensor-core` must not expose public `TypedTensor` aliases.
  Backend-capable typed tensors are owned by `tenferro-tensor`.
- `tenferro-tensor-core` must not own a tensor-storage family. There is one
  public tensor family, in `tenferro-tensor`: host data is the canonical
  `TypedTensor<T, R, Host>` / `TypedTensorView<'a, T, R, Host>`, and the
  default scalar set (`DefaultScalars`), the scalar-set trait and its
  declaration macro, and the dtype-erased external value (`ErasedHostTensor`)
  are built on it rather than on a second host container (#1946 F8). Core keeps the scalar
  tags and their promotion facts (`DType`, `TensorScalar`, `define_scalar_tag!`,
  `MemberKind`, `MemberSpec`, `promote_specs`, `promote_in_set`) and the
  rank/layout metadata and validation.
- `define_scalar_set!` expands `$crate::TypedTensor<_, $crate::DynRank, $crate::Host>`
  from `tenferro-tensor`, so a
  crate that declares its own scalar set depends on `tenferro-tensor` (not only
  `tenferro-tensor-core`).
- `tenferro-tensor` owns concrete runtime tensor values, arbitrary-stride typed
  views, backend traits, and backend-independent contracts. Its
  `TensorElementwise::elementwise_read_into` hook is required at backend
  implementations; tensor itself does not instantiate a CPU strided kernel.
- `tenferro-cpu` owns `CpuEngine`, CPU provider selection, thread policy,
  public resource-pool controls, and its narrow runtime-registration adapters
  for preparation metadata and runtime-owned execution.
- `tenferro-cpu-basic` owns the shared CPU buffer pool, full-overwrite guard,
  and host strided-storage adapters. It has no dependency on ordinary or fused
  CPU kernel families.
- `tenferro-internal-cpu-kernels` owns ordinary dtype-dispatch elementwise
  kernels and pool-aware one-shot read-into replay. It depends on basic but does
  not own fused execution.
- `tenferro-cpu-fused` owns runtime-DAG fused elementwise execution and depends
  on basic plus `strided-fused`; it does not depend on ordinary kernel code.
  Both families receive the enclosing CPU context and pool. `tenferro-cpu` links
  `tenferro-cpu-fused` only with its `fused` feature (default `full`); the
  `dtype-*`, `fused`, `nn` and `simd-math` features select compiled kernels and are
  forwarded by `tenferro-linalg` (#2909).
- `tenferro-gpu` owns GPU backend implementation and transfer helpers.
- `tenferro-runtime` owns graph construction, compilation, execution,
  immutable runtime snapshots/reconfiguration, preparation SPI/cache substrate,
  scheduled-graph staging, runtime-owned compiled-graph execution, extension
  runtime registration, and extension cache ownership.
- `tenferro-xla` owns StableHLO lowering, explicit host-layout conversion at
  the XLA boundary, and runtime PJRT plugin loading.
- `tenferro-ad` owns core semantic AD transforms, eager AD surfaces and traced
  AD helper APIs. `tenferro-internal-ops/src/ad/` retains shared vocabulary,
  context/support helpers and residual metadata, not core graph AD rules.
- Device, placement, and error concepts are owned by the crate that uses them:
  `tenferro-tensor` owns backend-independent tensor contracts,
  `tenferro-gpu` owns GPU backend details, and each operation-family crate owns
  operation-specific parse/planning errors.
- Standard operation families stay in direct crates. Do not add a root
  `tenferro` facade path for them.

## V. Extension Boundary

Operation families are first-class crates, not modules hidden behind a facade.

`tenferro-linalg` (and `tenferro-einsum` / `tenferro-fft` in
[tensor4all/tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs)) own their public
operation APIs, extension payloads, shape/dtype inference, runtime
registration, and operation-specific tests. When they support AD, they register
AD rules for their extension families instead of adding those rules to a
monolithic tensor type.

Custom external crates follow the same pattern:

1. Implement an extension operation payload.
2. Expose a small Rust API around it.
3. Register an extension runtime with `tenferro-runtime` when execution needs
   family-specific runtime state or caches.
4. Register AD rules through `tenferro-ad` when gradients are supported.

See [`../guides/custom-operations.md`](../guides/custom-operations.md) and
[`../spec/extension-op.md`](../spec/extension-op.md).

## VI. AD Boundary

`tenferro-ad` owns the current `SemanticProgram -> SemanticProgram` AD
transforms. `tenferro-internal-ops` still owns the primitive rule vocabulary
used to implement those transforms, while operation-family semantic rules live
with the crate that owns the operation semantics.

This is the current split:

```text
tenferro-internal-ops  primitive rule vocabulary
tenferro-ad            semantic transforms and public eager/traced AD APIs
operation crates       optional extension-family semantic rules
```

## VII. Documentation Notes

Historical files under `docs/plans/` may describe older crate names and should
not be treated as current architecture. This file, `REPOSITORY_RULES.md`,
`AGENTS.md`, and the crate `Cargo.toml` files should agree on the live crate
split.
