# GPU Backend Design

This document describes the implementation; it does not override it. The
manifests and `crates/tenferro-gpu/src/cuda/` are authoritative if prose drifts.
Execution uses a caller-held `tenferro_gpu::cuda::CudaEngine`, opened with
`CudaEngine::open(device_id)` and borrowed mutably for operations. The `cuda`
feature is opt-in. WebGPU, Metal execution, and the Apple shared CPU/Metal path
are not provided today; there is no `webgpu` feature or provider module.
HIP/ROCm is not implemented and has no feature.

The implementation is in `crates/tenferro-gpu/src/cuda/`. It builds on
`t4a-cuda-runtime` and the `t4a-cuda-kernels` catalogue, not CubeCL or CubeK.
`CudaBackend` is the CUDA storage-seam marker, not the operation entry point.
There is no `CudaExecSession`, `with_backend_session`, or `with_cubecl` entry.
The raw vendor-call boundary is `CudaEngine::with_raw` in `cuda/raw.rs`;
`cuda/engine.rs` owns the engine state, and `cuda/launch.rs` binds and launches
the external catalogue's kernels. CubeCL is retired; the legacy names above
do not describe an available execution path.

The engine of the one-route redesign is separate: `cuda/one_route` has its own
runtime and raw scope and shares no state with `CudaEngine`. See
[`one-route.md`](one-route.md).

Historical CubeCL/CubeK fork evaluations and earlier design records do not
specify the current dependency or execution contract.

See also:

- [backend-contract.md](../spec/backend-contract.md) for engine and placement rules,
- [Devices and GPU](../guides/devices-and-gpu.md) for current operation/dtype
  coverage and CUDA library compatibility,
- [CUDA engines and pinned transfers](../guides/engines-and-transfers.md) for
  caller-held engines and explicit transfer completion,
- `crates/tenferro-gpu/Cargo.toml` and the root `Cargo.toml` for features and
  dependency pins.

## Current Module Structure

```text
crates/tenferro-gpu/src/gpu/
    mod.rs                 backend-neutral storage identity, allocations and errors

crates/tenferro-gpu/src/cuda/
    mod.rs                 CUDA seam marker and exports
    engine.rs              caller-held CudaEngine and engine-owned state
    runtime.rs             t4a-cuda-runtime adapter and submission locking
    storage.rs             CUDA allocations wrapped as tensor storage
    transfer.rs            explicit upload/download and pending transfers
    pinned.rs              reusable pinned host buffers
    pending.rs             pending transfer handles
    publication.rs         published values and completion frontiers
    dispatch.rs            typed catalogue planning and argument marshalling
    launch.rs              NVRTC artifacts, bound functions and launches
    structural.rs          engine structural/read/write operations
                           (structural/activation.rs: fused activations;
                            structural/fast_kernels.rs: specialized single-axis index_select
                            and by-value scalar axpby)
    fusion.rs              fused elementwise catalogue integration
    cutensor.rs            cuTENSOR contraction and permutation integration
    vendor.rs              cuBLAS integration (GEMM, strided-batched GEMM, BLAS-1 dot)
    raw.rs                 engine-scoped vendor stream, spans and scratch
    foreign_module.rs      foreign-source CUDA compilation, persistent artifact cache and module handles
    runtime_adapter.rs     prepared-runtime engine registration
    event_domain.rs        prepared-runtime event integration
```

`crates/tenferro-linalg/src/gpu/` owns cuSOLVER/cuBLAS linalg integration.
`tenferro-fft`, in
[tensor4all/tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs),
owns cuFFT loading, plans and execution. These
operation crates use the CUDA engine rather than owning another execution
session or runtime.

## Kernel Ownership

Reusable static CUDA kernel sources, entry ABIs and `plan_*` validation belong
to the external `t4a-cuda-kernels` catalogue. They do not live under
`tenferro-gpu/src/kernels/` or `src/cubecl/`; those directories are absent.

Tenferro owns tensor semantics, placement and allocation-domain checks,
conversion of tensor layouts to catalogue operands, argument marshalling,
engine dispatch and vendor-library integration. `cuda/launch.rs` composes the
catalogue's source modules, prepares NVRTC artifacts through the runtime,
binds functions and launches them. The engine of `cuda/one_route` has a runtime
of its own, so `cuda/one_route/combine.rs` prepares and binds the four strided
entries it uses itself; it adds no kernel source. `cuda/fusion.rs` integrates the catalogue's
fusion support. Do not restore a parallel CubeCL kernel path.

An activation (`TensorAnalytic::activation_read`, one core semantic op per activation) is a `FusionPlan` over the
catalogue's element-wise vocabulary, not a tenferro-local kernel source:
`cuda/structural/activation.rs` describes the region and the catalogue's
emitter produces the CUDA entry from the same `abi.cuh` helpers the
per-operation entries use, compiled with the same NVRTC options, so an instruction
is the same device code on the same bits either way; the fused result therefore
matches the shared composite bit for bit for non-NaN inputs (a NaN input stays NaN,
possibly with a different sign or payload). The engine prepares each region once and
keeps it, one slot per (activation, real dtype). Every activation (`sigmoid`, `silu`,
`softplus`, `gelu`, `gelu_tanh`) has a region (#2971): the ones with a constant or a
branch use the constant operands and compare/select of the fusion vocabulary
(`t4a-cuda-kernels#44`, in the pinned 0.5.1) and follow the composite's
operation order. The region is compiled with `--fmad=false`, so no `a + b * c` in the
formula is contracted into an `fma` and the bit-identity above holds for `gelu_tanh`
too. A dtype other than `F32`/`F64` is refused with `UnsupportedDType`.
The rows come from one producer, `activation_fragment(op, operand, base)`: the
standalone plan wraps it over `Input(0)`, and the planner's elementwise region
translator (`elementwise_region.rs::fusion_plan`) splices the same rows in place
when the activation sits inside a region, so the region stays one launch and gives
the standalone bits.

## Dependency Source

The root workspace declares the `t4a-cuda-runtime` and `t4a-cuda-kernels`
dependencies in `[workspace.dependencies]`. `crates/tenferro-gpu/Cargo.toml`
makes them optional workspace dependencies, enabled together with `cudarc` by
`cuda`. The runtime comes from `tensor4all/t4a-gpu-backend` at a git pin
carrying the `DeviceAllocator` hook and `CachingAllocator` (`t4a-gpu-backend#22`,
tracked in `scripts/git-pin-content-exceptions.toml` ahead of the next crates.io
release); the kernel catalogue comes from `tensor4all/t4a-cuda-kernels` at the
crates.io exact version `=0.7.0`. The manifests, not a copied dependency stanza
here, are the source of truth for these sources.

`t4a-cuda-kernels` 0.7.0 (tag `t4a-cuda-kernels-v0.7.0` at `5a2f97a3`) is the
ABI 19 release. It carries the ABI 16 tiled layout-taking elementwise entries
and rank limit of 25 from 0.5.0/0.5.1 (`tensor4all/t4a-cuda-kernels#46`, #47),
the `ReduceOp::AbsSum` reduction used by the matrix 1/inf norms (#3158), and
the ABI 18 softmax and normalization row families (#3138). The workspace depends
on the crates.io exact version with no `git`/`rev`.
`scripts/git-pin-content-exceptions.toml` therefore holds no entry for it; the
former warning-grade entry was removed in the same change.

There are no current CubeCL/CubeK dependencies to update or restore. Historical
fork-version evaluations remain historical, not setup instructions.

## Runtime And Cache Ownership

A `CudaEngine` owns a `CudaRuntime`, prepared catalogue dispatchers, cuTENSOR
state, pending prepared runs and an extension-cache store. Its `&mut` borrow
is the operation-exclusivity contract; the engine is `Send`, not `Sync`.
`CudaRuntime` adapts `t4a_cuda_runtime::Runtime` and owns the stream,
allocation domain and transfer state. Explicit transfers use that same
runtime's submission lock and stream.

`CudaRuntime::synchronize()` is the explicit CUDA host barrier. There is no
CubeCL launch queue or physical-stream pool to flush or select. Vendor calls
bind to the stream lent by the engine's raw scope.

A native operation submits its launches and returns a device-resident handle without
waiting. The host observes the result through a download, which waits for its own
copy, or through `CudaRuntime::synchronize()`; an operation built from several
launches behaves the same way, because stream order already orders the launches and
the stream-ordered frees of their scratch. A scheduled run's nodes pay no wait
per node either: the run's retirement is their barrier (#2382), and a standalone
eager operation now follows the same rule (#2666). Destinations default to
`alloc_zeroed`. A destination that its
launches overwrite completely may come from `alloc_uninit` instead, converted
with `UninitBuffer::assume_init` only after the writing launch is admitted, and
with an `// INVARIANT:` marker that names the check proving the full overwrite.
The reductions do this for their output and their split partials (#2406). They
also write the squeezed result shape directly, since a compact column-major
buffer holds the same bytes with or without unit axes.

cuTENSOR and cuBLAS integration lives in `tenferro-gpu`; cuSOLVER integration
lives in `tenferro-linalg`. `cuda/vendor.rs` issues the cuBLAS calls the engine itself
needs (GEMM, strided-batched GEMM, and the BLAS-1 conjugate dot behind
`Engine::vdot_read`). It loads the library through the `cudarc` bindings, so it
finds it on the loader path (`LD_LIBRARY_PATH`) and does not read
`TENFERRO_CUBLAS_PATH`; `tenferro-linalg` keeps its own `libloading` loader
for the factorization calls it owns, and that one honors the override. cuFFT
loading and opaque plan entries remain owned
by `tenferro-fft`. Its `cufft-plans` entries live in the executing engine's
extension-cache store, not a caller-owned `FftExecutionCache`. The plan entry
retains the required work-area byte size, while execution obtains fresh scratch
through the raw scope and synchronizes before returning. See
[`tenferro-fft`'s `cuda/plan.rs`](https://github.com/tensor4all/tenferro-sci-rs/blob/main/crates/tenferro-fft/src/cuda/plan.rs)
for lifecycle and error handling.

The CUDA library path overrides are:

| Variable | Library owner |
| --- | --- |
| `TENFERRO_CUTENSOR_PATH` | cuTENSOR in `tenferro-gpu` |
| `TENFERRO_CUBLAS_PATH` | cuBLAS loader in `tenferro-linalg` (`tenferro-gpu`'s vendor seam loads through cudarc's soname search) |
| `TENFERRO_CUSOLVER_PATH` | cuSOLVER in `tenferro-linalg` |
| `TENFERRO_CUFFT_PATH` | cuFFT in `tenferro-fft` |

CUDA operation paths implemented through NVIDIA libraries report load or
provider errors when the required library is unavailable or lacks support;
they must not silently fall back to native kernels. See the guide's
[compatibility matrix](../guides/devices-and-gpu.md#cuda-and-nvidia-library-compatibility)
for the supported runtime and library combinations.

## Operation-Crate Interop Boundary

Operation crates receive the caller's engine. When handed an erased `Engine`,
the CUDA leaf's `cuda::raw::with_cuda_engine` visitor recovers the CUDA engine
through `Engine::native_engine()`; it does not construct or enter another
engine. Vendor execution then uses `CudaEngine::with_raw(op, closure)`.

The closure receives `cuda::raw::Session`, which lends the runtime's stream,
validated tensor spans and scratch. This is a raw CUDA scope, not the removed
backend-session admission mechanism. Work must use that scope's stream and
obey the raw method and vendor-library safety contracts. Whole-tensor
transfers run outside the scope: it holds the runtime submission lock, so
re-entering transfer admission from it is not supported.

`cuda/raw.rs` defines the stream, tensor-span, scratch, retention,
synchronization, and foreign-source module compilation (`Session::module`,
`ModuleOptions`, `ModuleHandle`, backed by `cuda/foreign_module.rs`) operations.
`Session::module` compiles caller-owned CUDA source with explicit
`ModuleOptions::fmad` (no `Default`), caches loaded modules per `CudaRuntime`
keyed by `(source, effective options, target arch, NVRTC version, driver
version)`, and persists CUBIN images in the runtime's shared
`TENFERRO_CUDA_ARTIFACT_CACHE` directory under the same
`TENFERRO_CUDA_ARTIFACT_CACHE_MIB` LRU bound, stats, and clear controls.
`CudaRuntime::with_current_context` is the separate
context guard for vendor lifecycle work that only sets up state and enqueues
nothing. `tenferro-linalg` uses `with_raw` for cuSOLVER/cuBLAS calls;
`tenferro-fft` uses the context guard for plan lifecycle work and `with_raw`
for execution. There are no CubeCL sub-sessions or CubeCL bindings in this
contract.

`Session::tensor_write` (exception E34, #3025) is the bridge from a caller's
borrowed `TensorWrite` to a vendor call that writes through it.
`Session::tensor_mut` covers only a whole owned tensor; `tensor_write` also
takes a compact view and returns the address of its first logical element with
the byte length of its logical span. The returned `TensorMut` borrows the
`TensorWrite` mutably, so the destination can neither be used nor handed out
again while the span is alive. Host storage and another runtime's
allocation are `RuntimeState` errors, a dtype other than the requested one is a
`Validation` error that names both, and a noncompact view is `Unsupported`.
The method neither copies, transfers nor synchronizes. The in-place C2C FFT in
`tenferro-fft` is its first user.

For a checked downstream example, see
`docs/tutorial-code/src/bin/cuda_vendor_interop.rs`. For ordinary tensor calls,
use `CudaEngine`, `cuda::upload_tensor`, `cuda::download_tensor`, and the
[CUDA quickstart](../guides/devices-and-gpu.md#cuda-quickstart).

## Kernel Metadata And Launch Contract

### Tiled elementwise route (#2973)

`strided_unary_launch` and `strided_binary_launch`
(`crates/tenferro-gpu/src/cuda/structural/elementwise_layout.rs`) choose between
the layout-taking entries and their tiled twins, `Entry::TiledUnary` /
`Entry::TiledBinary` (`t4a_cuda_tiled_{unary,binary}`, ABI 16). The tiled entry
is taken when `t4a_cuda_kernels::select_tile_axes(out, operands)` returns axes
(rank 2..=`MAX_RANK`, an operand transposed along the destination's unit-stride
axis, both tile extents at least `TILED_MIN_EXTENT` = 16) **and**
`tiled_refusal` (`crates/tenferro-gpu/src/cuda/tiled_route.rs`) finds nothing to
refuse. It refuses, in this order: a nonzero layout offset on the destination
or any operand, a broadcast operand (stride 0 along an axis of extent above 1),
and a batched launch (more than two axes of extent above 1). Those launches keep
the layout-taking entry. `Dispatcher::tiled_unary` / `tiled_binary` apply the
same check and return `Error::Unsupported` to the caller, so a tiled call with
such layouts is an explicit error, not a silent different read.

The kernels crate documents the tiled entries as bit-identical to the
layout-taking ones (NaN payload aside) and its device source starts each
operand at `layout.offset`, as the strided walk does; the restriction is a
conservative one because no CUDA device has compared the two entries from this
repository. Lifting it needs such a run for the shape in question. The planners
(`plan_tiled_*`) are documented to run the strided planner first, and in the
crates.io release 0.5.1 they do (`src/lib.rs:2454` for unary, `:2482` for
binary, before `tiled_launch`), so validation, including the allocation-span
check, is shared.

Owned dense tensors use column-major logical layout. Borrowed CUDA views carry
shape, signed strides and offsets; a supported strided entry consumes that
layout, while an entry requiring compact input stages a same-device copy.
Neither case implies a host transfer.

For supported dtypes, `to_contiguous_read` materializes CUDA views on-device.
`copy_read_into` accepts valid source and non-overlapping destination regions of
the same runtime, including ranks above the catalogue's by-value layout limit.
Non-flat wide copies use `StridedToStrided`'s general symbol with device-resident
geometry; neither operand needs tensor-sized staging. Compact copies retain the
layout-free exact-copy path. Source and destination allocations must not alias.
Other write entries retain their documented by-value layout rank limit.

A materialized view whose fastest destination axis reads the source at the
second axis' extent, whose second axis is the source's fastest at stride one,
and whose remaining axes are one compact run in the source goes through the
catalogue's `TiledTranspose` entry instead of the generic strided decoder: the
source's two fastest axes have swapped, which is a batched two-dimensional
transpose the tiled kernel can serve from shared memory. The derivation lives in
`cuda/structural.rs::tiled_transpose_geometry`, and it is a selection, not a
fallback tier: a view the entry does not address, or a launch its planner
refuses, takes the generic materialization the operation already had.

Before that selection, `coalesce_compact_view` merges every pair of adjacent
destination axes the source continues through (`s[k + 1] == s[k] * e[k]`) and
drops extent-one axes. The merged view names the same elements in the same
destination order, so both by-value entries read it in place of the original:
`[2, 0, 1]` of a compact source becomes one pair swap, and a high-rank view
whose fast axes are one run can fit the by-value layout. The default tile is
tried first; the catalogue's `32 x 8` member is tried only when the planner
refuses the default, which happens when the source run exceeds the
`grid.y` limit at a 16-wide tile.

`copy_read_into` into a destination that is a permuted view of one compact span
at its allocation's base (`dense_destination_order`) is the same
materialization: the source is read in the destination's stride order, and the
copy writes the span's first `len` elements through the by-value entries above
(through `cutensorPermute` first when the merged view has rank 9 or more, see
below). A destination at a nonzero offset, with a gap, overlap, broadcast or negative
stride, or one still above the by-value rank after merging, keeps
`StridedToStrided`.

The by-value materialization allocates its destination uninitialised: both
entries write every destination element, so a zero fill would be a full extra
pass. The wide (device-geometry) path still allocates zeroed.

### Specialized single-axis `gather` and by-value `axpby` (#3109, #3108)

`cuda/structural/fast_kernels.rs` compiles one fixed-capacity NVRTC module on top
of `t4a_cuda_kernels::source::ABI_HEADER` with `--fmad=false` and caches its four
bound entry points on `CudaEngine` for the engine's lifetime:

- **Single-axis `gather` (`index_select`, #3109)**: after `coalesce_gather_view`
  merges contiguous free window axes and `plan_gather` validates shapes and
  allocation spans, `select_index_select_geometry` recognizes a single collapsed
  and indexed axis with compact batch indices flattening to `0..K` and 0, 1, or 2
  window axes outside the batch block (`[inner, K, outer]`). `inner == 1`
  (including rank-2 `gather_axis0`) launches `t4a_tenferro_index_select_axis0`
  with a 2D `(k, o)` grid where each thread loads its clamped index once and
  streams coalesced writes along `k`; `inner > 1` launches
  `t4a_tenferro_index_select_inner` with a 3D `(i, k, o)` grid for contiguous
  inner copies. Both overwrite an uninitialised destination (`alloc_uninit_tensor_bytes`),
  avoiding the zero-fill pass. Every other gather configuration falls back to the
  catalogue's `t4a_cuda_gather`.
- **By-value `axpby` (#3108)**: `axpby_read_into_accum` passes `alpha` and `beta`
  by value in a 48-byte `#[repr(C)]` kernel argument struct, eliminating the
  per-call host-to-device coefficient upload for both contiguous and strided
  updates. After `coalesce_strided_pair`, contiguous spans (including offset
  compact views) run `t4a_tenferro_axpby_flat` with 128-bit vectorized
  loads/stores (`Vec2F64` / `Vec4F32`) when 16-byte aligned and scalar handling
  for unaligned offsets or tail elements; non-contiguous layouts validated by
  `plan_combined_strided` run `t4a_tenferro_axpby_strided` with narrow 32-bit
  coordinate decoding when `len <= i32::MAX`.

A coalesced view of rank 9 or more is materialized by `cutensorPermute`
(`cuda/cutensor.rs::permute`). The route was introduced when 8 was the
catalogue's by-value limit and such a view had only `MaterializeStrided`'s
general symbol and `StridedToStrided`'s walk of every axis per element, which made
a rank-18 or rank-23 reversal an order of magnitude slower than a
bandwidth-bound copy (`gpu/permutation`'s `reverse_18d_3` and
`reverse_23d_128x2`, #2528). t4a-cuda-kernels 0.5.0 (ABI 17) raises `MAX_RANK`
to 25, so ranks 9 to 25 now also have by-value entries, but no device here has
compared them with the vendor on those views. The route's floor is therefore its
own constant, `cuda/structural.rs::VENDOR_PERMUTATION_MIN_RANK` (9), not
`MAX_RANK`: a view in that range is offered to the vendor before the by-value
entries. Moving the floor needs an A100 comparison of the two rows. The view is
selected by `cuda/structural.rs::vendor_permutation_applies`: a rank from
`VENDOR_PERMUTATION_MIN_RANK` up to the descriptor's own limit
(`VENDOR_PERMUTATION_MAX_RANK`), a dtype the compute descriptor serves, no zero or negative stride, a base pointer that keeps the 16-byte
alignment the descriptor declares, and source and destination in different
allocations (`cutensorPermute` is undefined for aliased operands, while the native
element-wise copy documents that precondition instead of detecting it). This is a
provider selection, not a fallback tier: a view below the floor keeps the tiled or
by-value entries, and the vendor route never widens to a layout the predicate
rejects.

Two failure classes on that route stay distinct, and only one of them is a dead
end. Setup that cannot be planned at all — no library file, no handle, or a
descriptor, operation or plan the library refuses — returns
`cutensor::PermuteFailure::Unusable`; the destination is untouched, so the
catalogue's own wide entry finishes the operation and
`CudaEngine::note_vendor_permutation_fallback` counts it rather than hiding it.
That entry is a real provider for the same layout, which it served before the
route existed, so this is selection between two complete implementations, not the
silent native downgrade the vendor contract forbids for a vendor-owned
operation. A failure of the planned call returns `PermuteFailure::Submitted` and
is an error: the destination may then be partly written. A permutation plan joins
the handle's plan cache under a reserved key prefix, and `cutensorPermute` takes
no workspace, so no workspace buffer is allocated for one. A routed destination
the caller owns costs no fill; a fresh one is allocated zeroed, because the raw
scope that registers operands for the library can only register initialised
buffers.

Plan construction is failure-atomic. A plan is a bundle of native handles — up to
four tensor descriptors, an operation, a plan preference and the plan — created in
stages whose later steps can fail, so `cutensor.rs::PlanBuild` owns them while they
are being built and destroys whatever exists if the build stops part-way; only a
complete bundle is handed to the cache. The cache itself destroys the plan it is
asked to insert when it cannot retire the oldest entry, because such a plan was
never stored and nothing has run against it.

The cache holds 128 plans on a device of 64 GiB or more and 32 on a smaller one
(`plan_cache_bound`, #2777), and evicts the oldest. An evicted plan may still be read
by a launch queued on the stream, so it is not destroyed at once. Instead
`cutensor.rs` records a CUDA event on the runtime's stream and queues the plan
behind it. Every launch of a plan goes on that one stream, so the event completes
after the plan's last use. The next insertion destroys the plans whose event
`cuEventQuery` reports complete. At most 32 plans wait this way. Past that bound
the host polls the oldest event, while the work queued after it keeps running.
Only when no event can be created or recorded does an eviction drain the stream,
as it did before tenferro-rs #2706. That drain was a `cuStreamSynchronize`,
which stalled the host, and it was also where the allocation pool returned idle
memory above its release threshold. The next large allocation then mapped that
memory again. A workload with more distinct shapes than the cache holds paid
both costs on every miss.

Contraction destinations follow the same no-transfer rule. An owned compact
`Tensor` destination is written directly by cuTENSOR; a `TensorWrite::View`
destination contracts into a compact same-device scratch of the view's shape and
writes the region once through `ContiguousToView`, up to
`t4a_cuda_kernels::MAX_RANK` modes. `admit_dot_destination` refuses read-only
storage, host tensors or views (never an implicit transfer), foreign allocations,
views past that rank and dtypes outside `F32`/`F64`/`C32`/`C64` before staging an
operand or allocating scratch. The capability table records the direct owned
route as `write_output: Native` and the view scratch route as
`strided_output: FallbackCopy`.

A contraction plan is created with a workspace limit. The plan cache keeps only
the bytes each call needs: once the plan exists, the plan's own
`CUTENSOR_PLAN_REQUIRED_WORKSPACE` ("exact required workspace in bytes that is
needed to execute the plan"), or the limit if the library does not report it
(`workspace::call_bytes`, #3030). Each `contract` call borrows a buffer of that
size from the runtime's active allocator and drops it once the call is enqueued
(`cuda/cutensor/workspace.rs::run_with_workspace`). Under the default `vmm`
allocator, dropping returns the block to `CachingAllocator`'s per-stream cache
in stream order with no driver free; under `TENFERRO_CUDA_ALLOCATOR=pool`,
dropping enqueues `cuMemFreeAsync` on the runtime's one stream, after the
`cutensorContract` that used it. Either way, the release is in stream order and the
allocator can serve the same bytes to the next call; the handle holds no
workspace between calls. A handle-wide workspace grown to the largest limit ever
seen would keep one operand-sized recommendation live for the rest of the run
(#2998). Under both allocators each call pays one zero-filled allocation
(`Runtime::alloc_zeroed`, enqueuing `cuMemsetD8Async`), because `t4a-cuda-runtime`'s
raw scope registers only initialised `Buffer`s (`UninitBuffer::assume_init`
requires a full overwrite, which library scratch never guarantees).

The limit is decided when the plan is built, from what is known then and not
from a constant (`workspace::plan_limit`): the plan gets
`CUTENSOR_WORKSPACE_DEFAULT`'s recommendation unless that cannot be had. Two
conditions fall back, and only these two. When the recommendation cannot be
estimated, the plan is created with `CUTENSOR_WORKSPACE_MIN`. When the
recommendation exceeds the memory the pool and the device can supply at that
moment — the pool's idle reserved bytes plus `cuMemGetInfo`'s free bytes, the
counters `cuda/pool_trace.rs` reads — the plan is created with that amount, but
never under the minimum and never above the recommendation. With the device's
free memory unreadable, nothing bounds the recommendation. Each fallback is
counted per condition on the handle, and with `TENFERRO_CUDA_POOL_TRACE` on it
prints one `workspace fallback` line naming its condition and numbers. A plan
built under memory pressure keeps its smaller limit while it stays cached.
The limit is never lowered to `CUTENSOR_WORKSPACE_MIN` to save memory: on the
#3030 A100 spike (n30m14 complex64), MIN made the run 1.9× slower and left the
peak at 35.3 GB, and borrowing the requirement instead of the limit removes the
estimate's slack (about 63 MiB on the largest plan) without changing the kernel.

### Coalescing VMM allocator and `TENFERRO_CUDA_ALLOCATOR` (#3030)

Merging this default flip requires a passing A100 acceptance run with evidence
attached to the PR; this is a merge prerequisite, not a runtime switch.

The coalescing VMM caching allocator (`vmm`) is the
default CUDA allocator when `TENFERRO_CUDA_ALLOCATOR` is unset, empty, or
whitespace-only, and is explicitly required when set to `vmm`. Setting
`TENFERRO_CUDA_ALLOCATOR=pool` selects the driver's stream-ordered
`CUmemoryPool` (`t4a_cuda_runtime::Runtime::open`). Any other value is refused
at runtime open with `CudaDeviceError::Initialization` naming the accepted
values (`vmm`, `pool`).

On the unset/empty default path, `cuda/vmm.rs::open_runtime` queries
`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` on the device before
opening the allocator: if the attribute is `0` (for example on vGPU or WSL) or
querying the attribute fails, it falls back to `CUmemoryPool` and emits one
warning per process to stderr. When `TENFERRO_CUDA_ALLOCATOR=vmm` is explicitly
requested, a `0` attribute or query error fails runtime open with
`CudaDeviceError::Initialization` rather than silently downgrading to
`CUmemoryPool`. Otherwise it creates a per-runtime
`t4a_cuda_runtime::CachingAllocator` (ported from PyTorch's
`c10/cuda/CUDACachingAllocator.cpp` with `expandable_segments:True` in
`tensor4all/t4a-gpu-backend#22`) and opens the runtime via
`t4a_cuda_runtime::Runtime::open_with_allocator`:

- `t4a-cuda-runtime` creates no `CUmemoryPool` (`Stats::pool_id == 0`). Every
  `Buffer` and `UninitBuffer` — tensor storage, host uploads, cuTENSOR
  contraction workspaces, and `RawScope::alloc_zeroed` vendor scratch — is
  allocated from and returned to that single `CachingAllocator`. Because
  `RawScope` registers only initialised `Buffer`s, cuTENSOR contraction
  workspaces under `vmm` use `Runtime::alloc_zeroed` (enqueuing
  `cuMemsetD8Async` per call, matching the `pool` path) rather than an
  uninitialised scratch allocation, and dropping a workspace returns its block
  to `CachingAllocator`'s per-stream cache in stream order with no driver free.
- Allocations use torch's small/large expandable VMM segments (2 MiB / 20 MiB
  physical pages mapped on demand via `cuMemCreate`/`cuMemMap`/`cuMemSetAccess`),
  best-fit lookup by `(stream, size)`, block splitting, and neighbour coalescing
  on free (`try_merge_blocks`), with no hand-tuned caps or thresholds.
- On out-of-memory, `CachingAllocator` synchronizes pending cross-stream events,
  unmaps free pages (`release_cached_blocks`), and retries once before returning
  `Error::OutOfMemory`. tenferro-gpu maps that error, wherever it wraps a
  `t4a-cuda-runtime` failure (`cuda::error::runtime_source`), to
  `tenferro_tensor::Error::OutOfMemory` with `kind() == ErrorKind::OutOfMemory`
  and `requested_bytes()`, keeping the t4a error as its source (#3126). Callers
  can recover from OOM without depending on `t4a-cuda-runtime`; `Backpressure`
  and every other t4a failure stay `ErrorKind::RuntimeState`.
- `CudaRuntime::trim_pool(0)` forwards to `CachingAllocator::empty_cache()` so
  callers can explicitly return cached pages to the driver; non-zero
  `keep_bytes` is rejected with `CudaDeviceError::Initialization` (wrapping
  `Unsupported`) because `CachingAllocator` has no partial-keep trim.
- At teardown, `CudaRuntimeState` holds `t4a_cuda_runtime::Runtime` inside
  `ManuallyDrop`. When `synchronize()` proves the stream drained,
  `CudaRuntimeState::drop` drops `pinned_staging` and then explicitly drops
  `runtime`, so `t4a-cuda-runtime`'s `Domain::drop` frees quarantined buffers
  through the hook and calls `DeviceAllocator::close()` before destroying the
  stream, followed by dropping the `CachingAllocator` handle. When stream drain
  is unproven, `CudaRuntimeState::drop` leaks `runtime` (and its `Arc<Domain>`),
  `caching_allocator`, `pinned_staging`, `detached`, and `foreign_modules`, so
  `Domain::drop` neither invokes `DeviceAllocator::close()` nor destroys the
  stream against unproven work.
- Observability: `Runtime::stats()` reports `CachingAllocator::usage()`
  (`allocated_bytes`, `reserved_bytes`) as `pool_used_bytes` and
  `pool_reserved_bytes`, so `TENFERRO_CUDA_POOL_TRACE` and `cutensor.rs`'s
  `workspace::available_bytes` read the single active allocator directly. With
  `TENFERRO_CUDA_POOL_TRACE` enabled, `CudaRuntimeState::drop` also prints the
  final `CachingAllocatorStats` counters when the runtime closes.
- Public snapshot: `CudaRuntime::memory_info()` (#3125) returns
  `CudaMemoryInfo`, which pairs `cuMemGetInfo`'s device-wide free and total
  bytes with `Stats::live_bytes`, `pool_used_bytes` and `pool_reserved_bytes`.
  `CudaRuntime::stats()` stays `#[doc(hidden)]`; the trace and the cuTENSOR
  workspace bound read `cuMemGetInfo` through the same
  `CudaRuntime::device_memory` helper.

Catalogue planners receive validated dtype/layout/operation metadata and
produce the launch geometry. `cuda/dispatch.rs` calls the catalogue's `plan_*`
functions, then marshals runtime arguments in the entry's ABI order.
`cuda/launch.rs` uses catalogue `CLayout` parameters and runtime `Arg` values,
not CubeCL `TensorBinding`, `ArrayArg` or `#[comptime]` metadata. Shape extents,
strides, offsets and lengths must follow the selected catalogue entry's ABI;
do not reintroduce layout-specific CubeCL specializations.

Launch over the output or update domain using the catalogue plan. The dispatch
layer uses the plan's grid and block sizes rather than inventing a serial
fallback. Device addresses, byte spans and layout bounds must be validated
before unsafe launch arguments are submitted. The implementation sources are
`cuda/dispatch.rs`, `cuda/structural.rs` and `cuda/launch.rs`.

## Backend Allocation Ownership And Device Transfers

`StorageBuffer::Backend` owns provider storage. CUDA wraps a
`t4a-cuda-runtime` allocation in the GPU storage seam; views borrow that owner.
The engine runtime identifies the allocation domain. A matching device ordinal
alone does not make a foreign engine's allocation interchangeable.

Tenferro follows the PyTorch convention: no implicit CPU/GPU transfer at tensor
API boundaries. Upload host tensors with `cuda::upload_tensor` before CUDA
operations, and download with `cuda::download_tensor` before host inspection or
CPU-only execution. Same-device canonicalization is allowed, not a hidden
transfer. See `cuda/transfer.rs` for the blocking and pending routes and their
validation. The executable quickstart is
`crates/tenferro-gpu/examples/cuda_quickstart.rs`.

## Implemented Coverage

The [Devices and GPU coverage table](../guides/devices-and-gpu.md#coverage) is
the current operation/dtype summary. Backend implementation sources and tests
are authoritative; do not infer support from a historical CubeCL/CubeK design.
WebGPU, Metal and Apple shared CPU/Metal execution are not available, and ROCm
has no execution implementation.

### CUDA linalg driver notes

For CUDA SVD of square matrices of order 1 through 32, a product of trailing
batch dimensions greater than one enables cuSOLVER `gesvdjBatched` (#3061).
`Auto` batches `f64`, `f32` and `c64`, keeping `c32` on per-matrix `gesvd`.
`Fast` and `Jacobi` batch all four dtypes. Explicit QR and polar requests
remain per matrix. Empty inputs take the existing empty-output path.

One solver call consumes the packed column-major batch and one status
download checks convergence for every matrix. Thin and full square factors
have the same shape. The backend forms Vᴴ on the device. `svd_values` shares
the batch route with `NoVector` and one device element each for U and V,
without forming Vᴴ.

Single matrices, rectangles and orders above 32 keep per-matrix selection.
CUDA SVD follows a per-dtype accuracy-preserving default driver selection when
the caller leaves `SvdOptions::driver` at `SvdDriver::Auto` (#3056, #3058):
cuSOLVER Jacobi `gesvdj` when `max(m, n) <= 512` for `f64` and `<= 64` for
`f32`, and QR-based `gesvd` above those limits and for `c64`/`c32` at all sizes.
`SvdDriver::Fast` opts into the speed-first thresholds (`<= 1536` for `f64`,
`<= 2048` for `f32`, `gesvd` for `c64`/`c32`). Neither `Auto` nor `Fast` ever
selects the polar `Xgesvdp` (#2182). `SvdDriver::Jacobi` and
`SvdDriver::QrBased` force the family regardless of size, because the faster
driver depends on the spectrum and the shape, not the dimensions alone. The
driver is part of the traced op identity and survives pruning to the
values-only op; CPU providers ignore it. `gesvdj` returns V, so the backend
materializes the public `vt` output by copying V to V^H on the device. The
singular-values-only path still passes scratch U/V buffers to `gesvdj` because
cuSOLVER rejects null U/V pointers on that path.

Ordinary CUDA QR (the `qr`/`qr_with_options` provider hooks) does not inspect the cuSOLVER
`geqrf`/`orgqr` device `info` flags, so forward QR issues no host barrier.
Synchronous provider return codes still propagate, and the doc-hidden compact
Householder hooks keep their own `geqrf` status read. The flags are not useful for QR: the illegal-argument
report is unreachable because shapes, dtypes, and dimensions are validated
before the vendor call, and an exactly zero `R` diagonal (rank deficiency) is a
valid factorization that cuSOLVER does not flag. A new CUDA decomposition should
add a status download only where the flag carries a failure the caller cannot
observe any other way, and never as an implicit host barrier on the forward
path.

CUDA `solve` and `lu_factor_solve` do not inspect the cuSOLVER `getrf` device
`info` flags and do not scan the packed LU diagonal, so the forward solve issues
no host barrier and performs no per-call non-singularity check. Shapes, dtypes,
dimensions, and leading dimensions are validated before the vendor call, and an
exactly singular factor is left to the caller's verification, as in
`torch.linalg.solve`. The public `lu_factor`/`lu` operations keep their `getrf`
status read and `Singular` error, and the forward solve also skips the
permutation-parity kernel that only the public LU outputs consume.

`SvdDriver::Polar` is the opt-in polar-decomposition routine; `Auto` never
selects it, and the explicit variant forces it at any size and dtype. It is the
fastest of the three drivers for `min(m, n) >= 256` on an A100 (see the
`cuda_svd_driver` benchmark), but its small singular values are only accurate to
about `1e-6` of the largest. Do not combine it with an `eps`-scale truncation
(a pseudoinverse or tensor-network truncation at `1e-12`..`1e-14`): the
perturbation can change the retained rank. Its 64-bit cuSOLVER call uses
matching real singular values and separate device/host byte workspaces. Both
matrix orientations are supported directly. Like `gesvdj`, it returns V and
needs an on-device adjoint for the public Vᴴ result. Values-only execution
selects `NoVector`, not a full decomposition. Host workspace and `h_err_sigma`
storage remain live through a completion barrier, including vendor-error paths.
`h_err_sigma` is cuSOLVER's absolute perturbation bound on the computed
singular values; tenferro rejects the factorization with a typed backend
failure (`ErrorKind::BackendFailure`) when the bound is not small relative to
the largest singular value (`h_err_sigma > 1e-6 * s_max`), instead of returning
silently wrong factors. The check pairs each batch member with its own spectrum
and names the failing batch. That check rejects both rank-deficient `F32`/`C32`
requests (#2182) and large dense single-precision inputs where cuSOLVER reports
an unreliable perturbation bound (for example, dense `f32` at `n = 2048` on
A100 / CUDA 12.6 reported `h_err_sigma = 1.409e3` against `s_max = 1.450e3`,
#3058). Separately, `Xgesvdp`'s queried device workspace grows with matrix size
and dtype (dense `c64` at `n = 2048` requests `348,522,624` bytes, #3058).
That workspace comes from the device pool and frees in stream order, so
device free memory bounds its size rather than any host-side byte budget,
while the scope keepalive remains subject to the runtime's pending-record
cap (`max_pending_records`, 1024 by default; #3093). A full SVD (`svd_with(&SvdOptions::default().shape(SvdShape::Full), ..)`,
the `LinalgBackend::svd_full` hook) accepts no driver option yet and uses
`Auto`; full Xgesvdp factors are covered internally without extending that
public API.

CUDA eigh routes by batch count, not by order. A real batch
(`batch_total > 1`) takes a batched cuSOLVER routine whenever the loaded
library provides one, because that replaces one launch per matrix with a single
launch; a single matrix keeps the per-matrix entry point, and so does a batch
whose batched routine is unavailable. Which batched routine depends only on the
driver: `EighDriver::Auto` and `EighDriver::DivideAndConquer` take
divide-and-conquer `cusolverDnXsyevBatched`, and `EighDriver::Jacobi` takes
Jacobi `syevjBatched`.

There is deliberately no size threshold. An earlier revision capped batched
Jacobi at order 32 and described that as a cuSOLVER restriction; issue #1852
showed the manual documents that limit for `gesvdjBatched`, the SVD routine,
not for `syevjBatched`, which accepts any order. Measured on an A100, each
batched routine beats its own per-matrix loop at every order from 8 to 512, so
no order exists at which falling back is faster.

`Auto` therefore no longer reproduces the pre-driver behaviour bit for bit on
batched input: it is defined as the fastest divide-and-conquer routine
available, and the batched entry point is a different cuSOLVER call. It is the
same algorithm at the same accuracy, and it made the default about 100x to
280x faster on batches (105 ms to 0.37 ms for 1024 8x8 `f64`; 70 ms to 0.69 ms
for 256 32x32). `EighDriver::Jacobi` retains a narrow advantage only up to
about order 32.

`cusolverDnXsyevBatched` and its `_bufferSize` companion are loaded
*optionally*, and batched divide-and-conquer eigh is a capability gated on both:
the two symbols must resolve and `cusolverGetVersion` must report at least
11.7.1, the release that introduced them
(`XSYEV_BATCHED_MIN_VERSION`). A cuSOLVER below that boundary is not a load
failure: the library still opens, `geqrf`/`orgqr`/`syevd`/`gesvd` keep working,
and only batched divide-and-conquer eigh takes the per-matrix `syevd` loop. The
loader reports that once, when it opens the library (issue #2413, verified on an
A100 with cuSOLVER 11.6.1 / CUDA 12.4, where the dense suite passes):

```text
tenferro-linalg: cuSOLVER 11.6.1: batched eigh unavailable, using per-matrix syevd
```

Optional loading is therefore the chosen design, not a rejected alternative.
The rejected alternative was a mandatory symbol plus a raised floor, because
that turns a missing optimisation into a total cuSOLVER load failure.

The toolkit baseline stays at CUDA 12.6.2 (12.8 enables the full CUDA feature
set) as the configuration CI tests. That is a library floor for the tested
stack, not a hardware one: the loader resolves cuSOLVER at runtime, and CUDA
12.x supports the same GPU architectures throughout, so no hardware or driver
requirement changes.

A caller that promised one launch per batch states it rather than inspecting the
loader's warning: `EighOptions::batch_policy` defaults to
`EighBatchPolicy::AllowPerMatrixFallback` (the routing above) and
`EighBatchPolicy::RequireBatched` refuses the per-matrix loop for
`Auto`/`DivideAndConquer` on a real batch, returning a typed `Unsupported` error
that names `cusolverDnXsyevBatched`, which fact is missing (unresolved symbols or
a version below the floor), and the `syevd` loop it declined
(issue #2616). `syevjBatched` is a required symbol and predates the floor, so a
Jacobi batch always satisfies the requirement, and a batch of at most one matrix
is one call, so the policy never refuses it.
`tenferro_linalg::cuda_batched_eigh_available()` reports the same capability
before the call; a cuSOLVER that cannot be loaded is a typed load error there,
never `false`. Launch-count strictness is not an `EighDriver`: the driver picks
the algorithm family, and a provider without a batched routine cannot honour a
family value. That is why the policy is refused on CPU and in a lane too.

As with the SVD driver, the eigh driver is part of the traced op identity and
survives pruning to the values-only op, and CPU providers ignore it. The batch
policy is part of the op identity as well, but pruning `Eigh` to the values-only
`EighVals` **drops** it: that op carries no policy and its recomputed spectrum
accepts the per-matrix loop.

## Tests

Use the repository's local GPU gate for CUDA validation, as described in
`AGENTS.md`. Focused ignored GPU tests can be run on a configured CUDA
12.6.2-or-newer machine with:

```sh
CUDA_PATH=/usr/local/cuda-12.6 \
LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:/usr/lib/x86_64-linux-gnu/libcutensor/12:$LD_LIBRARY_PATH \
  cargo test -p tenferro-gpu --features cuda -- --ignored
```

These are correctness tests, not benchmarks. CUDA 12.8-or-newer driver and
NVRTC libraries enable the full CUDA feature set; consult the guide's
compatibility matrix rather than the retired CubeCL runtime policy.
