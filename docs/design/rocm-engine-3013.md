# ROCm engine in tenferro-gpu (`src/rocm/`)

Status: **slice 1 implemented but parked for 0.15.1, slices 2-6 proposed** (issue
[#3013](https://github.com/tensor4all/tenferro-rs/issues/3013), Part 1; parent
design issue [#2489](https://github.com/tensor4all/tenferro-rs/issues/2489)).
Slice 1's engine skeleton (the additive `rocm` feature on `tenferro-gpu` and
`src/rocm/` with device discovery and selection, placement, storage over the HIP
runtime's allocation pool, explicit host transfers, synchronisation and error
classification) is parked for 0.15.1: the feature and the git-pinned HIP runtime
were removed from the publishable graph and `src/rocm/` and `tests/rocm_engine.rs`
are behind `#[cfg(any())]`. The ROCm backend returns in a minor release once
`t4a-hip-runtime` is published on crates.io (see `CHANGELOG.md` `[0.15.1]`).
Contraction, linalg and FFT still stage through host slices, and
[gpu-backend-design.md](./gpu-backend-design.md) stays the description of what the
operation surface implements. When an implementation slice lands, it moves the
parts it implements into that document and the
[Devices and GPU guide](../guides/devices-and-gpu.md), and marks them here as done.

This document fixes the module layout, the layering against the CUDA engine, what is
shared and what is per-vendor, the feature and CI story, and the behaviour when ROCm is
absent. Decisions the issue's maintainer comment already took are restated as
constraints, not reopened. The decisions those constraints left over are in §10, each
with the reason it is the decision.

## 1. Constraints taken from #3013 and #2489

- **Routes.** Contraction is option A: rocBLAS GEMM plus device permutation, on every
  device targeted now. FFT is **rocFFT called directly**, with plan reuse in the engine
  and normalisation on device. Linalg is the `tlinalg-gpu` `rocm` provider
  (rocSOLVER directly; hipSOLVER only if a gap forces it) on device buffers.
- **Out of scope.** These exclusions are the accepted scope of #3013 (owner
  decisions, not reopened): hipFFT — ROCm is the only target, so calling rocFFT
  directly gives plan reuse and avoids loading a second shim; loading hipTensor in any
  form (so the "decide before load" gfx gate and its child-process probe are deferred
  with it); a separate CDNA route — the only AMD device lane today is the RDNA gfx1150
  runner (§2), so CDNA is deferred with the wave64 work (§5.1, Q7); AD and fusion
  parity (M6 of #2489).
- **Coexistence (M0 of #2489).** `cuda` and `rocm` are additive Cargo features; a
  feature never disables or reroutes another, and nothing selects a vendor through
  `cfg(not(...))`. Which vendor serves a tensor is a property of where the tensor lives,
  decided at run time. A tensor of the other vendor is refused with an error, never
  moved implicitly.
- **Allocation and retirement.** The ROCm engine reuses the contracts of the #3030
  allocator design (§"Coalescing VMM allocator" in
  [gpu-backend-design.md](./gpu-backend-design.md)) and the runtime-owned retirement of
  [gpu-workspace-retirement.md](./gpu-workspace-retirement.md): the same observable
  behaviour, not necessarily the same allocator (§6, Q2).
- **Kernel catalogue.** The HIP kernels are the `t4a-cuda-kernels` sources at the
  pinned `=0.5.1` (ABI 17), compiled with hiprtc. No AMD-specific kernel source is
  added to tenferro.
- **No new dependency in this PR.** The design names the crates the implementation
  will need (§7); adding them is the first implementation slice's change.

## 2. What exists today

| Piece | Where | Status |
| --- | --- | --- |
| HIP runtime: one stream, one coalescing caching allocator (VMM, synchronous `hipMalloc` fallback), stream-ordered buffers, blocking copies, raw vendor scope, load rules | `t4a-hip-runtime` 0.1.0 in `tensor4all/t4a-gpu-backend` (`crates/t4a-hip-runtime`, design `docs/design/hip-runtime.md` there) | merged upstream (t4a-gpu-backend#30), **not on crates.io**; no dependency in the 0.15.1 tree (the git pin was removed and slice 1 is parked, Q1) |
| Run-time loaded `libamdhip64`, rocBLAS, rocSOLVER tables | `t4a-hip-sys` 0.1.0, same repository (transitive) | merged upstream, not on crates.io; not a dependency yet |
| hiprtc compilation of the `t4a-cuda-kernels` text with a `HIP_PRELUDE` | `t4a-hip-kernels`, same repository (t4a-gpu-backend#21) | merged upstream, not on crates.io; one kernel exercised in tenferro's sense, an 11-module hiprtc survey run. **Not a dependency yet**: slice 2 adds it, and it still requires `t4a-cuda-kernels` 0.4.0 rather than the 0.5.1 the catalogue expects |
| Host-slice rocBLAS contraction | `tenferro_linalg::rocm_contract` (#2847) | tensor-free oracle, stages through host |
| Host-slice rocFFT | `tenferro_linalg::rocm_fft` (#2849) | tensor-free oracle, stages through host |
| Run-time vendor selection | `tenferro_linalg::gpu_provider` (#2844) | capability layer only |
| `GpuBackendKind::Rocm` | `tenferro-tensor/src/memory.rs` | placement vocabulary only |
| Backend-neutral GPU seam (`Backend`, `Buffer<B>`, `GpuError`) | `tenferro-gpu/src/gpu/mod.rs` | written for a second vendor; used by CUDA and Metal |
| Real-device lane | `.github/workflows/CI_rocm.yml`, profile `rocm-device` (#3014) | `workflow_dispatch` on the gfx1150 runner; release gate |

## 3. Module layout

The ROCm engine is a sibling of `src/cuda/`, one file per responsibility, with the same
names where the responsibility is the same. Files the CUDA engine has and ROCm does not
need in this issue are listed afterwards with the reason.

```text
crates/tenferro-gpu/src/rocm/
    mod.rs              RocmBackend seam marker, rocm_available(), exports
    device.rs           rocm_devices(), RocmDeviceId, RocmDeviceInfo (name, gcnArchName
                        without the :xnack suffix, wave size, total memory), RocmDeviceError
    identity.rs         RocmGfxTarget, RocmDeviceUuid (the CUDA identity.rs counterpart)
    engine.rs           caller-held RocmEngine (Send, not Sync; &mut is the exclusivity
                        contract) and engine-owned state
    runtime.rs          RocmRuntime over t4a_hip_runtime::Runtime: stream, allocation
                        domain, submission lock, memory_info(), synchronize()
    error.rs            mapping of t4a-hip-runtime / vendor failures into GpuError and
                        tenferro_tensor::Error (OutOfMemory kind, requested bytes)
    storage.rs          t4a-hip-runtime buffers wrapped as gpu::Buffer<RocmBackend>
    transfer.rs         explicit upload_tensor / download_tensor (blocking, §6)
    dispatch.rs         catalogue plan_* calls and ABI argument marshalling
    launch.rs           t4a-hip-kernels programs, per-runtime module cache, launches
    structural.rs       movement/permute, elementwise, reductions, gather/scatter,
                        linalg auxiliaries over the catalogue
    contract.rs         pairwise contraction lowering onto rocBLAS (§5.2)
    vendor.rs           rocBLAS integration: gemm, gemm_strided_batched, dot
    raw.rs              RocmEngine::with_raw and raw::Session (stream, tensor spans,
                        scratch) for tenferro-linalg and tenferro-fft
    capability.rs       const ROCm capability table, compiled without the feature
    runtime_adapter.rs  prepared-runtime engine registration (rocm_runtime_engine_registration)
    event_domain.rs     prepared-runtime event tokens over the shared admission/retirement
    tests/              module-local tests (REPOSITORY_RULES "Unit Test Organization")
```

Operation crates keep owning their vendor integration, as on CUDA:

```text
crates/tenferro-linalg/src/gpu/rocm/   rocSOLVER/rocBLAS calls through tlinalg-gpu's rocm
                                       provider, inside RocmEngine::with_raw
crates/tenferro-fft/src/rocm/          rocFFT loading, plan entries in the engine's
                                       extension-cache store, execution in with_raw
crates/tenferro-einsum/                recognises RocmEngine where it recognises CudaEngine
                                       and routes pairwise steps to rocm::contract
```

Not mirrored in this issue:

| CUDA file | Why ROCm has none yet |
| --- | --- |
| `cutensor.rs`, `cutensor/` | hipTensor is out of scope; contraction is `contract.rs` + `vendor.rs` |
| `fusion.rs` | fusion parity is M6; the capability table declares fused regions unsupported, so the planner emits none for a ROCm engine |
| `vmm.rs` | §6, Q2: the allocator is the runtime's, not tenferro's |
| `pinned.rs`, `pending.rs`, `publication.rs` | `t4a-hip-runtime` has blocking copies only; the pending/published API is absent, not stubbed (§6, Q8) |
| `foreign_module.rs` | the raw foreign-source compilation hook is CUDA-extension surface (#2208); a ROCm counterpart waits for a consumer |
| `tiled_route.rs` | the ABI 16 tiled entries are compiled like any other module; a separate route decision waits for a HIP measurement |
| `live_trace.rs`, `pool_trace.rs`, `trace_flag.rs` | diagnostics; `memory_info()` is enough for the first slices |

## 4. Layering against the CUDA engine

The layering is the CUDA one with each vendor component replaced one for one:

```text
tensor op (tenferro-einsum / -linalg / -fft / core semantic ops)
  -> engine entry           CudaEngine            | RocmEngine
  -> dispatch               cuda/dispatch.rs      | rocm/dispatch.rs   (same plan_* calls)
  -> launch                 NVRTC (t4a-cuda-runtime) | hiprtc (t4a-hip-kernels)
  -> vendor seam            cuda/raw.rs Session   | rocm/raw.rs Session
  -> vendor library         cuBLAS/cuTENSOR/cuSOLVER/cuFFT | rocBLAS/rocSOLVER/rocFFT
  -> runtime                t4a-cuda-runtime      | t4a-hip-runtime
  -> driver                 libcuda               | libamdhip64
```

- **Runtime.** `RocmRuntime` adapts `t4a_hip_runtime::Runtime` exactly as `CudaRuntime`
  adapts `t4a_cuda_runtime::Runtime`: one stream, one allocation domain and one rocBLAS
  handle per runtime, created on first use and kept, not per call. The HIP current
  device is per thread, so every entry that touches HIP goes through the runtime's raw
  scope, which makes the device current (`t4a-hip-runtime` §2).
- **Device.** `rocm_devices()` lists devices only when `libamdhip64` loads; the device
  report carries the gfx target and wave size the dispatch layer needs (§5.1).
- **Dispatch.** Catalogue planning is vendor-neutral already: `t4a-cuda-kernels`
  `plan_*` validates dtype, layout and operation and returns launch geometry.
  `rocm/dispatch.rs` calls the same planners and marshals the same ABI argument order;
  only the launch call and the argument type differ.
- **Vendor seam.** `RocmEngine::with_raw(op, closure)` lends a `rocm::raw::Session` with
  the runtime's stream, validated tensor spans and scratch. `tenferro-linalg` and
  `tenferro-fft` reach the engine through it, never through a runtime of their own,
  the same contract as `CudaEngine::with_raw` (gpu-backend-design.md,
  "Operation-Crate Interop Boundary"). `cuda::raw::with_cuda_engine` is the separate
  helper that downcasts an engine behind `&mut dyn Engine` to a concrete `CudaEngine`;
  the ROCm counterpart downcasts to `RocmEngine` and then opens `with_raw`.
- **Prepared runtime.** `rocm/runtime_adapter.rs` registers the engine with
  `tenferro-runtime` like `cuda_runtime_engine_registration`, with
  `DeviceKind::Gpu(GpuBackendKind::Rocm)` placement and a ROCm hardware class, so a
  prepared program is never admitted on the other vendor's engine.

## 5. Operation routes

### 5.1 HIP kernel catalogue

The engine compiles the catalogue modules it needs through `t4a-hip-kernels`
(movement/permute, elementwise, reductions, gather/scatter, the linalg auxiliaries),
against ABI 17 of `t4a-cuda-kernels` `=0.5.1`, for the device's own gfx target.
Compiled programs are cached per runtime and persisted on disk keyed by
`(source, options, gfx target, hiprtc version, HIP runtime version)` (Q9).

Wave size is a plan input. On the devices targeted now (RDNA, wave32) it equals the
CUDA warp the catalogue was written for. A wave64 device opens, but any entry whose
plan depends on the sub-group width is refused with `Unsupported` naming wave64 until
the catalogue takes the width as a parameter (Q7). No kernel is silently run with a
wrong width.

### 5.2 Einsum (rocBLAS GEMM, option A)

A pairwise step of the contraction tree (the tree itself is planned exactly as for
CPU and CUDA) is lowered to `[batch, free, contracted]` over device buffers:

1. when the required permutation is a plain transpose of a 2-block matrix view, it is
   folded into `transa`/`transb` (`ab,cb->ac`);
2. otherwise the operand is permuted on device with the catalogue's movement kernel;
3. `rocblas_{s,d,c,z}gemm`, or `rocblas_{s,d,c,z}gemm_strided_batched` when a batch
   mode exists (no host loop over the batch);
4. the output is permuted on device when the requested order differs.

The lowering (steps 1, 2 and 4 as a plan) is a pure function of shapes, strides and the
spec, so it is tested without a device and shared with the host-slice oracle (§8).
Dtypes: f32, f64, c32, c64 on every targeted device. Single-operand terms (traces,
partial sums) use the catalogue reductions, as on CUDA; other dtypes are refused.

### 5.3 Linalg (rocSOLVER + rocBLAS)

`tenferro-linalg`'s tensor ops dispatch a `RocmEngine` to the `tlinalg-gpu` `rocm`
provider inside `with_raw`, on device buffers, with **the same supported-op list and
error contract as the CUDA engine**. An op the CUDA engine serves and rocSOLVER cannot
is refused with `Unsupported` naming the missing routine; that list is recorded in the
capability table, not discovered by a failing call. hipSOLVER is added only if such a
gap is found and is its own decision.

### 5.4 FFT (rocFFT, direct)

`tenferro-fft` gets `src/rocm/` beside `src/cuda/`. Plans are entries of the executing
engine's extension-cache store keyed by `(shape, dtype, direction, axes, batch,
placement)` and are created once and reused; the work area comes from the raw scope's
scratch. Batched and axis-subset transforms follow the CUDA route. Normalisation is a
catalogue scale kernel on device. rocFFT is opened from the directory of the mapped
`libamdhip64`, like rocBLAS and rocSOLVER (`t4a-hip-runtime` §3), so its table belongs in
`t4a-hip-sys` rather than in a tenferro `libloading` loader (Q4).

## 6. Allocation, transfer and retirement

The contracts of the CUDA engine (#3030, gpu-workspace-retirement.md) are reused as
observable behaviour:

| Contract | CUDA | ROCm |
| --- | --- | --- |
| allocator | VMM `CachingAllocator` (default) or `CUmemoryPool` | the runtime's coalescing `CachingAllocator` (VMM with synchronous `hipMalloc` fallback); one per runtime, freed on drop. Decision (2026-12-18, #3013): the caching allocator from `t4a-hip-runtime`, `hipMemPool` not used (Q2) |
| frees | stream-ordered return to the allocator | stream-ordered return to the runtime's coalescing caching allocator |
| destinations | `alloc_zeroed` by default; `alloc_uninit` only with an `// INVARIANT:` naming the full-overwrite check | same rule |
| out of memory | `tenferro_tensor::Error::OutOfMemory`, `kind() == ErrorKind::OutOfMemory`, `requested_bytes()`, runtime error as source (#3126) | same mapping in `rocm/error.rs` |
| vendor workspace | borrowed per call from the raw scope, retired in stream order | same |
| teardown | drop the runtime only after `synchronize()` proves the stream drained; otherwise leak it | same |
| memory snapshot | `CudaRuntime::memory_info()` (#3125) | `RocmRuntime::memory_info()` from the device's `totalGlobalMem` and the runtime allocator's live/reserved pool counters |
| transfers | blocking and pending routes, pinned staging | blocking only (`t4a-hip-runtime` stage 1); no pending/pinned API until the runtime has completion handles (Q8) |
| operation completion | submit and return without a host wait; run retirement is the barrier (#2382, #2666) | same |

"No implicit host round trip" is checked per operation: the engine's host-copy byte
counters must not move during einsum, linalg or FFT calls (§8).

## 7. Shared versus per-vendor

**Shared, used as is:**

- `src/gpu/mod.rs`: `Backend`, `Buffer<B>`, `GpuError` / `SeamError`. ROCm implements
  `Backend` with `type Allocation = t4a_hip_runtime::Buffer`.
- `t4a-cuda-kernels` source text, ABI and `plan_*` planners.
- Placement vocabulary (`GpuBackendKind::Rocm`) and the capability-table types
  (`OperationCapability`, `SupportLevel`).
- The contraction-tree planner in `tenferro-einsum` and the FFT plan descriptors of
  [fft-backend-execution.md](./fft-backend-execution.md).

**Shared, with a gate change only** (this is the whole of the CUDA-side diff the
implementation may make): `src/event_domain_admission.rs` and `src/event_retirement.rs`
contain no CUDA type; their `#[cfg(feature = "cuda")]` in `lib.rs` widens to
`#[cfg(any(feature = "cuda", feature = "rocm"))]`, and the `gpu` gate (`pub mod gpu`
and the `tenferro_tensor::*` import, at this head
`#[cfg(any(feature = "cuda", feature = "metal"))]`) widens to
`#[cfg(any(feature = "cuda", feature = "metal", feature = "rocm"))]`.

**Extracted when the second user appears** (rule of two, not up front):

- the pairwise GEMM lowering plan of §5.2, today inside `tenferro_linalg::rocm_contract`,
  moves to a vendor-neutral module in `tenferro-gpu` with the ROCm engine as its first
  device user; the CUDA engine keeps cuTENSOR and is not changed;
- argument marshalling in `cuda/dispatch.rs` is not refactored into a generic layer
  in this issue. `rocm/dispatch.rs` repeats the thin marshalling; a common helper is
  extracted only if review of the second copy shows identical code (Q3).

**Per vendor:** runtime, allocator, device identity, compiler (NVRTC versus hiprtc)
and artifact cache, vendor libraries and their loaders, capability tables, error
mapping, transfer routes.

**New dependencies the implementation adds** (not this PR): `t4a-hip-runtime`,
`t4a-hip-kernels` (and `t4a-hip-sys` transitively) from `tensor4all/t4a-gpu-backend`,
as optional workspace dependencies enabled by `rocm`. None is on crates.io yet (Q1).
For 0.15.1 the `t4a-hip-runtime` git pin was removed and slice 1's `rocm` feature is
not in the publishable graph; when the engine returns in a minor release, slice 1's
`t4a-hip-runtime` dependency returns first and the catalogue crates arrive with the
dispatch slices that need them.

## 8. Feature gating, tests and CI without an AMD GPU

**Features.**

```toml
# crates/tenferro-gpu/Cargo.toml when the engine returns (removed from the 0.15.1
# publishable graph; the kernel crates are added by slice 2)
rocm = ["dep:t4a-hip-runtime"]
```

The `tenferro-gpu` `rocm` feature is not in the 0.15.1 tree: the skeleton is parked
behind `#[cfg(any())]` until `t4a-hip-runtime` is published, while the
`tenferro-linalg` `rocm` feature and its host-slice paths remain.
`tenferro-einsum`, `tenferro-fft` and `tenferro-linalg` gain (or extend) `rocm` with
`"dep:tenferro-gpu", "tenferro-gpu/rocm"`. Every feature is additive; `cuda,rocm`,
`metal,rocm` and all three together must build. Code that today reads
`#[cfg(not(feature = "cuda"))] { false }` (for example the engine-type check in
`tenferro-einsum/src/extension.rs`) gains a ROCm arm instead of a second `not`. No
ROCm library is linked: everything is opened at run time, so a host without ROCm builds
and runs the `rocm` feature. `tenferro-ad` gets no `rocm` feature in this issue (M6).
REPOSITORY_RULES.md (backend features bullet), AGENTS.md "GPU Status" and the guide are
updated by the slice that adds the feature.

**Tests on a host without an AMD GPU** (every hosted lane):

- default features: unchanged;
- when the engine returns, `rocm` and `cuda,rocm` for `tenferro-gpu`,
  `tenferro-einsum`, `tenferro-fft` and `tenferro-linalg`: clippy `--all-targets` and
  the lib/doc tests, added to the `run_profile.py` entries that already build
  `tenferro-linalg --features rocm` (#2489 M3/M4); in 0.15.1 `run_profile.py` builds
  only `tenferro-linalg --features rocm` and `tenferro-linalg --features cuda,rocm`;
- device-free unit tests: contraction lowering plans, capability table rendering,
  error mapping, discovery against a fake probe, refusal of a foreign-vendor tensor;
- device tests are `#[ignore]` in the GPU-less lanes; a broken install fails instead
  of skipping (§9). On the device lane a missing device fails the run rather than
  letting the tests return early: the `rocm-device` profile sets
  `TENFERRO_REQUIRE_ROCM=1` (Q5), so `rocm_available()` panics and the run exits
  non-zero.

**Tests on the AMD device** (`CI_rocm.yml`, profile `rocm-device`, gfx1150 runner,
`workflow_dispatch`): `rocm-device` runs only the `tenferro-linalg` host-slice
integration tests (`tests/rocm_fft.rs`, `tests/rocm_contract.rs`); `run_profile.py` no
longer builds `tenferro-gpu --features rocm` or runs `--test rocm_engine`. The
`tenferro-gpu` skeleton device test (`crates/tenferro-gpu/tests/rocm_engine.rs`,
slice 1) is parked behind `#![cfg(any())]` until `t4a-hip-runtime` is published. When
the engine returns in a minor release, each implementation slice extends the
`run_profile.py` `rocm-device` command to the affected crates' ignored device tests
with the `rocm` features they need, with the require-device guard above. The ignored
tests of `tenferro-gpu`, `tenferro-einsum`, `tenferro-fft` and `tenferro-linalg`
with `rocm` are checked against

- the host-slice entries of #2847/#2849, which stay as the tensor-free oracle until the
  engine replaces them, and the CPU route, in f32/f64/c32/c64;
- the batched and transposed specs of `tenferro-linalg/tests/rocm_contract.rs`;
- device residency: zero host-copy bytes across each op (§6).

The run's `record.json` already records the libraries the loader opened; the engine
adds an assertion that no `libhiptensor` is mapped. The CUDA GPU partition
(`scripts/ci/cuda_test_partition.tsv`, regenerated by `gpu-partition-regen.yml` from
the CUDA run's device-open record, #3166) must not absorb the ignored ROCm tests: they
open no CUDA device, and the slice that restores the engine checks how the
regeneration classifies them before relying on it.

**Classification.** A change under `src/rocm/`, `tenferro-fft/src/rocm/` or
`tenferro-linalg/src/gpu/rocm/` is not CUDA-touching and does not need the A100 gate.
A change to the shared files of §7 is CUDA-touching and keeps the A100 gate.
`scripts/ci/change_policy.py` implements this with explicit ROCm path prefixes and
unit tests, so those prefixes do not reserve the A100 pod while shared and unknown
paths still do; the slice that restores the engine extends the `run_profile.py`
`rocm-device` entry to the `tenferro-gpu` device tests.

## 9. Behaviour when ROCm is absent or broken

The rule is the one `t4a-hip-runtime` already enforces: **absent is not broken**.

| Situation | `rocm_available()` | `rocm_devices()` | `RocmEngine::open` | device test |
| --- | --- | --- | --- | --- |
| no `libamdhip64` candidate (`libamdhip64.so.7`, then `.so.6`, under `$ROCM_PATH/lib` when `ROCM_PATH` is set and otherwise by bare soname) | `false` | `Ok(vec![])` (the runtime's `Unavailable { what, detail }` is folded into `Ok(vec![])`) | `Err(Unavailable)`, detail `HIP reports no visible ROCm device` | skips |
| library loads, zero devices | `false` | `Ok(vec![])` | `Err(Unavailable)`, detail `HIP reports no visible ROCm device` | skips |
| candidate exists but does not load, missing symbol, second HIP runtime mapped, empty `HSA_OVERRIDE_GFX_VERSION` | `false` | `Err(..)` with the runtime's typed reason | `Err(Open(..))` wrapping the same typed reason | **fails** |
| `TENFERRO_REQUIRE_ROCM` set and no usable device | panics, as `gpu_available` does under `TENFERRO_REQUIRE_GPU` | | | fails |

Per operation:

- **Foreign placement.** A CUDA, Metal or CPU tensor handed to a `RocmEngine` op is
  refused with `GpuError::ForeignDomain` / the engine's placement error. No upload,
  no reroute. Two ROCm runtimes on one ordinal are foreign to each other.
- **Unserved op or dtype.** `Unsupported` naming op and dtype, from the capability
  table, before any submission. No CPU fallback.
- **Missing vendor library.** The engine opens without rocBLAS, rocSOLVER or rocFFT;
  the first op that needs one fails with `Unavailable` naming the library and the
  directory searched. Library loading is lazy and cached per runtime.
- **hipTensor.** Never opened by any code path. Its presence on the host changes
  nothing.
- **Vendor-selection layer.** `gpu_provider::Request::Vendor(Rocm)` keeps its rule:
  unavailable means no provider, never the other vendor.

## 10. Decisions

These are the decisions the slices are built on. The owner answered Q1, Q4 and Q10 on
2026-12-18 (#3013), taking the recommendation in each case, and revised Q2 the same
day at 05:42Z; those four rows carry the decision and its date.

| # | Question | Decision | Rationale |
| --- | --- | --- | --- |
| Q1 | `t4a-hip-runtime`, `t4a-hip-sys` and `t4a-hip-kernels` are not on crates.io. Publish them, or depend on a git pin with an entry in `scripts/git-pin-content-exceptions.toml`? | **Publish the three crates as 0.1.x and depend on them with exact pins.** Decision (2026-12-18, #3013). Each publish still needs the maintainer's yes. For 0.15.1 the git pin `tensor4all/t4a-gpu-backend` at `d9aca53` for `t4a-hip-runtime` (with its `check-git-pin-content.py` exception entry pointing at #3013) was removed from the publishable graph, the `tenferro-gpu` `rocm` feature and engine skeleton were parked, and the ROCm backend returns in a minor release once the HIP runtime is published on crates.io (see `CHANGELOG.md` `[0.15.1]`). | Publishing a new crate needs the owner's explicit approval (AGENTS.md "Crates.io Publication"), so a registry pin cannot be a precondition for the slice; the exception made the git pin visible until the publishes happen, and removing the pin keeps it out of the 0.15.1 crates. |
| Q2 | Allocator: the runtime's `hipMemPool`, or a HIP port of the #3030 `CachingAllocator` (VMM through `hipMemCreate`/`hipMemMap`)? | **Start with the runtime's coalescing `CachingAllocator` (VMM); `hipMemPool` is not used.** Decision (2026-12-18, #3013, owner revision at 05:42Z): the caching allocator from `t4a-hip-runtime` replaces `hipMemPool`. A HIP port of the #3030 `CachingAllocator` inside tenferro stays later work, not part of this issue. | The pinned runtime already provides a stream-ordered coalescing allocator, so the engine inherits #3030's observable allocation, retirement and OOM behaviour with one allocation path rather than two; writing a second allocator inside tenferro is a change of its own. |
| Q3 | Extract shared dispatch/marshalling from `cuda/dispatch.rs` before writing `rocm/dispatch.rs`? | **No.** Write the ROCm copy, then extract only code review shows identical; the CUDA engine stays untouched beyond §7's gate change. | The two marshalling layers meet a different launch call; extracting before the second copy exists guesses at the abstraction (rule of two). |
| Q4 | Where does the engine FFT path live, and what happens to `tenferro_linalg::rocm_fft` and `rocm_contract`? | **Engine FFT in `tenferro-fft/src/rocm/`**, with the rocFFT table in `t4a-hip-sys`; remove the host-slice `rocm_fft` / `rocm_contract` once device parity is shown. Decision (2026-12-18, #3013). Until then they stay as the tensor-free test oracles, and their removal is a separate PR with a breaking changelog fragment. | rocFFT is the only FFT the target needs and plan reuse belongs in the engine that caches plans; the host-slice entries are the parity oracle the device lane compares against, so they go last, not first. |
| Q5 | Hardware-required switch: reuse `TENFERRO_REQUIRE_GPU` or add `TENFERRO_REQUIRE_ROCM`? | **`TENFERRO_REQUIRE_ROCM`**, checked by `rocm_available()`. | With one variable, a `cuda,rocm` build on the CUDA lane would fail its ROCm probe, and a two-vendor build could never run both lanes. |
| Q6 | Library path overrides (`TENFERRO_ROCBLAS_PATH`, ...) like the CUDA ones? | **No.** `ROCM_PATH` only, with the runtime's same-directory rule. | Per-library overrides allow exactly the mixed-install states the runtime refuses, and the CUDA overrides exist only because `dlopen` there predates a single-root rule. |
| Q7 | wave64 devices | **Out of scope with CDNA**: wave64 devices open, and any catalogue entry whose plan depends on the sub-group width refuses with `Unsupported` naming wave64. The width becomes a catalogue plan input in the `t4a-cuda-kernels` change that follows the CDNA proposal. | No CDNA device is targeted now, and no kernel may silently run at the wrong width. |
| Q8 | Pending/asynchronous transfers and pinned staging on ROCm | **Not in this issue.** `RocmEngine` has blocking transfers only until `t4a-hip-runtime` has completion handles; the pending/pinned API is absent rather than stubbed. | "No implicit host round trip" is about operations, which blocking transfers do not violate; a pending API without completion handles cannot be honoured. |
| Q9 | Persistent artifact cache for hiprtc code objects | **A separate `TENFERRO_ROCM_ARTIFACT_CACHE` directory** with the same LRU bound logic as CUDA's, keyed by `(source, options, gfx target, hiprtc version, HIP runtime version)`. | A separate namespace keeps CUDA and ROCm code objects from ever being mistaken for each other, and the key is what makes a cache hit correct. |
| Q10 | Required evidence for a ROCm-touching PR, given the device lane is `workflow_dispatch` on one self-hosted runner | **A `rocm-device` run on the PR head, linked from the PR body.** Decision (2026-12-18, #3013): required in review for PRs touching the ROCm paths of §8, not a required status check. Where the author has the AMD host, the equivalent local device run with `TENFERRO_REQUIRE_ROCM=1` is recorded in the PR's Verification section instead. A build-only run is not device evidence. | An offline self-hosted runner would block every PR, so the evidence is a review requirement; it is still required, so a ROCm path cannot land without a device result. |
| Q11 | `rocm` feature in `tenferro-ad` | **Not in this issue**; AD parity is M6. | #3013's scope ends before M6. |

## 11. Implementation slices

Each slice is one PR, and merges only with its device evidence (Q10):

1. **Skeleton. Landed, then parked for 0.15.1.** It added the `rocm` feature and
   git-pinned `t4a-hip-runtime`, `mod.rs`, `device.rs`, `identity.rs`, `engine.rs`,
   `runtime.rs`, `storage.rs`, `transfer.rs`, `error.rs`, §7's gate change, §9's
   absent/broken split as tests, the `rocm` device tests
   (`crates/tenferro-gpu/tests/rocm_engine.rs`, `#[ignore]` without a device,
   `TENFERRO_REQUIRE_ROCM=1` on the `rocm-device` lane), the `change_policy.py` ROCm
   path classification, and the `run_profile.py` GPU-less `rocm` entries. For 0.15.1
   the `tenferro-gpu` `rocm` feature and HIP git pin were removed from the publishable
   graph, `src/rocm/` and `tests/rocm_engine.rs` are parked behind `#[cfg(any())]`, and
   `run_profile.py` runs only the `tenferro-linalg` ROCm entries; the engine returns in
   a minor release once `t4a-hip-runtime` is published on crates.io (Q1,
   `CHANGELOG.md` `[0.15.1]`). **Still open from this slice:** `capability.rs` (it has
   no rows before the first dispatched op), and `runtime_adapter.rs` /
   `event_domain.rs` (prepared-runtime registration needs an engine that executes
   operations, so it lands with slice 2).
2. **HIP catalogue.** `dispatch.rs`, `launch.rs`, `structural.rs`: movement/permute,
   elementwise, reductions, gather/scatter, linalg auxiliaries; artifact cache. Device
   checks: compile through hiprtc and run each catalogue family on the device for its
   gfx target and wave size, including artifact-cache reuse; extend `rocm-device` to
   `tenferro-gpu`'s ignored tests and classify `crates/tenferro-gpu/src/rocm/`.
3. **Einsum.** `vendor.rs`, `contract.rs`, the shared lowering plan, `tenferro-einsum`
   routing; parity against #2847 and CPU, residency check on the device; extend
   `rocm-device` and classifier coverage for the einsum ROCm paths.
4. **Linalg.** `raw.rs` session users in `tenferro-linalg/src/gpu/rocm/`; supported-op
   list and capability rows. Device checks: each supported op against the CUDA
   provider/CPU with the same error contract and residency; extend `rocm-device` and
   classify `crates/tenferro-linalg/src/gpu/rocm/`.
5. **FFT.** Prerequisite: the rocFFT table upstream in `t4a-hip-sys` (a
   `t4a-gpu-backend` change, published or pinned per Q1), because §5.4 places the table
   there rather than in a tenferro loader; this slice does not start before it lands.
   Then `tenferro-fft/src/rocm/`, engine plan cache, device normalisation; parity
   against #2849 and CPU; extend `rocm-device` and classify
   `crates/tenferro-fft/src/rocm/`.
6. **Documentation.** Move the implemented parts into gpu-backend-design.md, the guide
   and REPOSITORY_RULES.md; record route and coverage from a device run. No hipTensor
   or CDNA result is claimed.
