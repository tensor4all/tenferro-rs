# FFT Backend Execution

> **Historical note:** `tenferro-fft` moved to `tensor4all/tenferro-sci-rs`. This design record keeps the historical crate and module names (`tenferro-fft`, `tenferro_fft`).

`tenferro-fft` separates FFT semantics from backend execution through the
public `FftBackend` capability. This boundary applies to direct tensor calls,
caller-owned repeated execution, and registered graph execution. A backend
that implements only `TensorBackend` is not FFT-capable.

## Validated request boundary

The tensor-facing and runtime entry points validate the operation, dtype,
axis, transform length, input shape, and real-spectrum constraints before
calling a backend. They pass the result as an immutable `FftPlanSpec`.

`FftPlanSpec` is a semantic execution request, not a vendor plan. It records:

- the FFT operation and normalization mode;
- the validated axes, in declaration order, and the optional requested
  transform length of each axis;
- the validated input dtype and shape; and
- the compact column-major input requirement of the current execution path.

Backend-specific choices such as the selected FFT provider, algorithm selection,
workspace size, stream identity, and device handles do not belong in the spec.
Those choices remain private to each `FftBackend` implementation.

The concrete `_into` surface uses `FftBackend::execute_fft_read_into`. Its
default reports `Unsupported`, so a backend must explicitly support writes into
caller-owned storage. It does not allocate a result through an implicit default
and copy it into the destination. See [caller-owned FFT destinations](cpu-fft-output-reuse.md#caller-owned-fft-destinations-2653)
for validation, cache ownership, allocation and gather contracts.

## N-dimensional requests

`FftOp` is the single request descriptor behind the eager, traced, and
extension execution surfaces: it declares one operation, the axes to transform
in declaration order, one optional requested length per axis, and the
normalization. A one-axis request is not a separate descriptor or code path; it
is the ordinary case with one entry in `axes`, and it produces exactly the
historical one-axis call.

`FftPlanSpec` carries the same axes. The extension executor splits a multi-axis
request into one single-axis spec per axis and calls the backend once per step,
so the `FftBackend` SPI, the plan cache key, and every vendor call stay
one-dimensional. Allocating execution uses `execute_fft_op` in
`tenferro-fft/src/lib.rs`; caller-owned destinations use a retained, prepared
schedule with the same axis ordering and per-axis backend capability. It performs no transform arithmetic: it chooses
the axis order, derives the per-axis operation, and threads the intermediate
tensor shapes.

Two properties follow from that arrangement and are tested:

- **Axis order.** Complex axes commute and keep their declared order. A real
  forward transform names its real axis last (the NumPy `rfftn` convention) and
  runs it first, because it must consume the real input; a complex-to-real
  inverse names its real axis last and runs it last. `R2cFull`/`R2cOnesided`
  therefore transform the real axis with the selected provider’s R2C and the other axes
  with the complex transform, and `C2r` mirrors that.
- **Normalization.** `FftNorm` applies once to the whole transform: for
  `P = prod(shape over axes)`, the selected direction is scaled by `1 / P`
  (`Ortho`: `1 / sqrt(P)` on both). The per-axis factors multiply to that one
  factor, so composing one-axis calls agrees with the n-dimensional entry
  point, while applying that whole-transform factor once per axis is a
  different transform: with `k = axes.len()` it leaves an extra `P^(k - 1)`
  (`P^((k - 1) / 2)` for `Ortho`).

Non-contiguous inputs are handled by the backend read path: the request is
executed against the borrowed input, so a strided view is canonicalized by the
same code that serves the one-dimensional borrowed surface, and only the
per-axis intermediates between steps are owned compact tensors.

CUDA currently runs one `cufftPlanMany` transform of that one-dimensional
length per axis over the resident tensor, and keeps every intermediate on the
device. A single multi-dimensional `cufftPlanMany` plan over the requested axes
is not implemented yet; it is the natural next step, and until then an
n-dimensional CUDA request costs one cuFFT plan plus its device-side
preparation per axis (the adapter's own scaling, Hermitian completion, and
transpose passes are unchanged and are not a single-kernel guarantee).

## Placement and fallback

An FFT backend executes on the input's existing placement. If it cannot handle
the operation, dtype, layout, or placement, it returns `Unsupported`. It must
not construct another backend, upload or download the tensor, or silently run a
host implementation.

The CPU implementation defaults to RustFFT and RealFFT on a caller-held
`CpuEngine`.
Allocating calls accept ordinary host tensors and matching managed tensors
through guarded host mappings. CPU `_into` accepts host storage destinations;
backend-backed destinations remain unsupported. The CUDA implementation uses
cuFFT on a caller-held `CudaEngine`. Callers select the engine explicitly;
neither implementation dispatches to the other. Cross-device movement remains
a caller-visible operation before or after FFT execution.

### CPU/FFTW execution

The optional `fftw` feature loads FFTW at runtime. Provider selection lives on
the caller-held `CpuEngine` and applies to concrete, eager, and traced
execution. FFTW shares CPU lane layout, real spectrum handling, and
normalization with the default provider. Its native plans use a separate
namespace in the existing extension cache and are keyed by provider
instance, precision, transform length, operation, and planner thread count.
As for RustFFT, the retained-byte estimate covers the key and the `Arc`
handle; FFTW's internal plan allocations are excluded.
FFTW threads and lane jobs never nest: lanes that can occupy the engine's
whole thread budget run as parallel jobs with single-threaded plans, and other
transforms run as one job with the provider's threaded plans. Threaded
planning and execution run through `Exec::external`, because FFTW's worker
threads keep the CPU mask of the thread that starts them. Loading calls
`fftw_make_planner_thread_safe` (FFTW 3.3.6+), so FFTW's own lock serializes
all FFTW planning in the process; tenferro installs no planner hooks. A
private tenferro lock covers what FFTW's lock does not: `fftw_init_threads`,
and setting the planner thread count together with the plan creation that
uses it. Other code that plans concurrently with an explicit thread count is
unsupported, because the count is process-wide and no lock spans another
library's set-and-plan pair and tenferro's.

### CUDA/cuFFT execution

#### Scoped pointer safety supersedes initial async intent

An earlier design intent allowed cached cuFFT calls to remain asynchronous
between cache-eviction events. An independent safety review superseded that
intent for #967: scoped CubeCL raw pointers do not carry a completion witness,
so a vendor call must not outlive the raw session that borrowed its
allocations. The current baseline therefore enters the credentialed raw
session (`with_raw`) and synchronizes the bound CUDA stream inside that
session, after vendor enqueue and before the session (and its tensor spans,
work area, and retention guards) return. Future asynchronous execution
requires a separately accepted event-backed external-use ownership design;
that work is outside #967.

`tenferro-gpu` owns the CUDA provider (`CudaEngine` and its `CudaRuntime`). The
CUDA FFT adapter is owned by `tenferro-fft` and uses the dynamically loaded
cuFFT library. Non-empty `TENFERRO_CUFFT_PATH` entries are
tried first, followed by `libcufft.so.11`, `libcufft.so.10`, and bare
`libcufft.so`, covering CUDA 12/cuFFT 11 and CUDA 11/cuFFT 10. It executes the
existing one-dimensional `fft`, `ifft`, `rfft`, and `irfft` operations on
tensors already resident on the exact borrowed `CudaRuntime`. It never uploads,
downloads, constructs a CPU backend, or falls back to RustFFT. The common CUDA
execution path is:

1. Move the requested transform axis to the final logical axis with the
   existing same-device CUDA transpose. If the axis is already final, skip the
   transpose. The inverse permutation restores the original logical order
   after execution.
2. For C2C and R2C, truncate or zero-pad the final axis on device to the
   validated requested length `n`. Zero-padding allocates and fills a semantic
   same-device zero tail; it never derives zero from input arithmetic, so NaN
   and infinity inputs cannot contaminate the padding. C2R does not prepare its
   input this way:
   `n` is the real output length, and the already validated half-spectrum is
   consumed unchanged.

   Semantic zero-padding is a preparation invariant, independent of FFT
   arithmetic. NaN/Inf propagation through the transform can differ between
   RustFFT/realfft and cuFFT algorithms; their nonfinite output classifications
   are not a cross-backend parity oracle. Test nonfinite padding by inspecting
   the prepared device input and comparing implicit with explicit zero-padding
   on the same backend. Finite inputs retain the CPU/CUDA numerical parity
   checks.
3. Execute one out-of-place rank-one `cufftMakePlanMany64` plan when the batch
   is nonzero. For canonical shape `[..., n]`, `batch` is the checked product of
   all leading extents. The exact column-major descriptor is:

   | Transform | `inembed` | `onembed` | `istride` / `ostride` | `idist` / `odist` |
   | --- | ---: | ---: | ---: | ---: |
   | C2C | `n` | `n` | `batch` | `1` |
   | R2C | `n` | `n / 2 + 1` | `batch` | `1` |
   | C2R | `n / 2 + 1` | `n` | `batch` | `1` |

   The rank-one `n` array and both rank-one embed arrays are always non-null;
   cuFFT ignores advanced stride and distance arguments when the corresponding
   embed pointer is null. This layout represents interleaved column-major
   lanes directly and avoids in-place real-transform padding and overwrite
   constraints.
4. Apply normalization on device because cuFFT is unnormalized. For
   `FftNorm::Backward`, forward uses `1` and inverse uses `1 / n`; for
   `Forward`, forward uses `1 / n` and inverse uses `1`; `Ortho` uses
   `1 / sqrt(n)` in both directions. A real-input full `fft` first receives
   the one-sided R2C result, then completes the Hermitian spectrum on device:
   for even `n`, append the reversed conjugate of bins `1..h - 1`; for odd
   `n`, append bins `1..h`, where `h = n / 2 + 1`. DC (and the Nyquist bin for
   even `n`) is not duplicated.

The in-place C2C entries follow another path; see
[CUDA in-place C2C](#cuda-in-place-c2c-3025).

If a non-transform axis is zero, the checked batch is zero. The backend
allocates the correctly shaped, correctly typed resident CUDA output and
returns before cuFFT loading, descriptor construction, cache lookup, or plan
creation. This preserves empty CPU semantics without requiring a vendor
library.

A cuFFT plan is device-bound, so it lives only in the cache the executing
engine owns and is released with that engine (#2206). The CUDA FFT adapter
never writes a plan into a caller-owned `FftPlanCache`: that cache may outlive
the engine and be handed to several engines, so it receives no cuFFT entry at
all. Direct concrete calls take the engine's own extension-cache store for the
call (`ExecutionEngine::take_extension_caches` / `restore_extension_caches`),
while eager and traced execution receive the same engine-owned store from the
runtime for the run, so both paths key their plans per engine. Because an
engine owns exactly one logical stream, engine identity is also stream
identity.

The CUDA namespace is `cufft-plans`. Its exact structural key contains the
CUDA runtime identity, device ordinal, transform dtype/kind, operation
direction, `n`, batch, `istride`, `idist`, `ostride`, `odist`, and the plan's
use (out of place, or in place with its work-area limit); embed extents are derived from the kind and `n`. Each entry retains that exact key
and checks full equality before reuse, so a cache-discriminator hash collision
cannot reuse a plan for a different request. The cuFFT work area is **not**
cached: it is a session-scoped CubeCL allocation created fresh inside each raw
execution session, so it is not charged. Every entry is charged for its
host-side metadata (key, plan handle, runtime and library witnesses,
workspace-size requirement). An in-place entry is also charged for
[the tables cuFFT keeps on the device](#cuda-in-place-c2c-3025); for an
out-of-place entry those tables, like other library-owned state, are not
counted.

The cuFFT adapter creates plans under `CudaRuntime::with_current_context`, a
scoped guard that activates the tenferro primary context and restores the
caller's previous device/context on exit (best-effort; failures are logged).
Execution enters the
credentialed raw session (`with_raw`): the plan stream is bound to the captured
CubeCL stream, a fresh work area is allocated, the input/output allocation
handles are retained, the vendor call is enqueued, and the bound stream is
synchronized before the session returns. If synchronization fails, the work
area and the input/output retention guards are intentionally forgotten so
allocation reclamation cannot race in-flight vendor writes (issue #967
invariant). The current `CudaRuntime` exposes one serialized CubeCL current
stream, and the mutable CUDA FFT engine serializes plan rebinding and
execution on that stream. The stream is therefore omitted from the cache key,
but `cufftSetStream` is called immediately before each execution. Subsequent
CUDA normalization, Hermitian completion, and axis restoration remain
stream-managed, and an explicit download synchronizes the final output. If
selectable concurrent streams are added, stream identity must become part of
the key before plan reuse is allowed.

That execution-time barrier is also what makes plan retirement cheap: a cached
plan has no queued work that references it, so eviction, `clear`, and engine
teardown never wait on the stream. `Drop` activates the retained context and
calls `cufftDestroy`; it does not synchronize. If the context cannot be
activated, the destroy call fails, or an execution's stream barrier failed
(which leaves that plan's completion unproven), the complete
plan/library/runtime witness bundle is intentionally leaked rather than
dropped while queued work may still be active. Cleanup failures are reported
without panicking.

### CUDA in-place C2C (#3025)

`FftExecutor::{fftn,ifftn,fft,ifft}_in_place` on a `CudaEngine` transform the
caller's device buffer itself. There is no transpose, staging or output tensor.
The buffer's address comes from `cuda::raw::Session::tensor_write`, and each
cuFFT call receives it as input and output, which is cuFFT's in-place mode.

Each selected axis of extent `n > 1` is one pass of strided rank-one C2C
executions. With `s` the product of the extents before the axis and `t` the
product of those after it, the stride is `s`. cuFFT takes one batch distance,
so the batch runs over the larger of the two groups:

| Case | batch | `idist` / `odist` | executions |
| --- | ---: | ---: | --- |
| `s >= t` | `s` | `1` | one per following index, `s * n` elements apart |
| `t > s` | `t` | `s * n` | one per preceding index, `1` element apart |

There is no multi-dimensional plan. The normalization factor of the whole
request is applied once, on device, after the last pass.

The only device scratch tenferro allocates is the cuFFT work area, one
uninitialized allocation of the largest size any pass needs. A batched pass may
use at most 256 MiB (`WORK_AREA_LIMIT_BYTES`). Before a plan is made, its
created handle, with auto-allocation off, is asked through
`cufftGetSizeMany64`. A batch above the limit is shrunk and asked again, and
the lines left over get their own plan. NVIDIA documents that answer as an
estimate, so the size the plan then reports is checked as well: a plan above the
limit is destroyed and made again on a new handle with fewer lines. If one line
alone exceeds the limit, the call is refused as `Unsupported`, with the typed
refusal (length, required bytes, limit) kept as the error's source. The exception is one
transform that covers the whole buffer: it cannot be split, so its work area is
unlimited, and it equals the buffer for large smooth lengths and is several
times larger for large primes. The tables cuFFT keeps inside a plan are not part
of either figure. They grow with the transform length, not with the batch, and
are released with the plan.

cuFFT does not report the size of those tables, so the cache charges an estimate
that errs high. It is 2 MiB per plan, plus twice one line's work area when the
length has a prime factor above 7 and cuFFT may use Bluestein's algorithm. This
covers all 234 C2C layouts measured on an A100 (cuFFT 11300), where a plan kept
2 MiB for every length made of 2, 3, 5 and 7, and 618 MiB for the C64 prime
length 10000019. The default 64 MiB store therefore holds about 30 in-place
plans. A plan whose charge alone exceeds the store's byte limit is not cached:
it serves its call, is destroyed afterwards, and evicts nothing. Raise the limit
of the engine's extension caches to keep such plans.

The engine is chosen from the buffer's placement, and a valid call asks
`native_engine()` once: `Engine` does not promise the same answer twice, so a
wrapper may forward its delegate only on the first call. A plain host buffer asks
for the CPU engine, and any other buffer asks for CUDA. The other backend is
asked only when the first one is absent, so that it can reject the call with
its own error, for example `RuntimeState` for a host buffer on a `CudaEngine`.

Validation, every plan of every pass and the work area come before the first
execution, so a failure there leaves the buffer unchanged. A vendor, stream or
scaling failure after that leaves its contents unspecified. All passes run in
order on the engine's one stream and share the work area; the stream is
synchronized once after the last pass.

An in-place plan may cover fewer lines than its key's batch, and the unlimited
plan of a whole buffer may have the geometry of a one-line remainder of a
batched axis. The plan's use is therefore part of the key, so neither can serve
the other or an out-of-place request.

## Apple shared execution

`AppleContext` owns one host-visible Metal runtime, one allocation domain, and
paired CPU and Metal backends. An explicitly uploaded tensor retains one
physical allocation while the paired CPU backend maps it and the paired Metal
backend launches it. New operation results receive new allocations in the same
domain. Mapping, kernel launch, and managed result writeback do not change the
context's explicit upload/download counters.

The CPU RustFFT adapter supports `F32`, `F64`, `C32`, and `C64`. Its guarded
path preserves the ordinary axis, batching, normalization, and padding rules.
The initial CubeK Metal adapter is deliberately narrower:

| Operation | Input/output | Current Metal constraints |
| --- | --- | --- |
| CFFT/IFFT | `C32` to `C32` | power-of-two length at least 2; requested length must equal the input-axis length |
| one-sided RFFT | `F32` to `C32` | power-of-two requested or input length at least 2; padding/truncation supported |
| IRFFT | `C32` to `F32` | power-of-two requested or inferred real length at least 2; padding/truncation supported |

`F64`, `C64`, full-spectrum real FFT, non-power-of-two sizes, foreign domains,
and device-local WebGPU buffers return typed errors. They never trigger CPU
fallback or an implicit transfer.

`EagerFftOps` (`sess.fft(&x)`, `sess.fft_with(&x, &opts)`) installs the same
FFT runtime against the borrowed `EagerSession` that wraps the caller's engine.
Consuming CPU-host in-place FFT is the session method
`sess.fft_in_place(x, &opts)` / `ifft_in_place` (exception E01 of
`docs/spec/generated/api-ops.md`). The adapter uses the
runtime owner's selected CPU, CUDA, or WebGPU capability;
it does not inspect placement to choose a backend and does not download,
upload, or select a CPU backend on behalf of a GPU operation. Traced CUDA use
likewise requires explicit engine registration and
`extension_module::<CudaEngine>(engine_id)` installation.

## Cache ownership

Every backend receives `FftExecutionCache`, which exposes one bounded typed
`ExtensionCacheStore` regardless of ownership path:

| Execution path | Cache owner | Lifetime and control |
| --- | --- | --- |
| `FftExecutor` | Caller-owned `FftPlanCache` | Reused across direct calls; caller configures capacity and uses `cache_stats` / `clear_cache`. Device-bound plans never enter it; a device backend keeps them in its engine instead. |
| Registered extension runtime | Engine-owned `ExtensionCacheStore` lent by the runtime for the run | Reused across graph runs on that engine; runtime limits, selectors, aggregate stats, and clear APIs apply to the lent store, and the store returns to the engine when the run ends |
| One-shot tensor/read helper | Temporary capacity-one `FftPlanCache` | Exists only for that call; it does not create hidden long-lived state |
| Host reference | Temporary capacity-one `FftPlanCache` | Explicit reference execution only; never selected as backend fallback |

`FftPlanCache` is a backend-neutral wrapper, despite its historical name. It
does not contain RustFFT-typed fields. Each backend stores private
`Send + Sync + 'static` entries through `FftExecutionCache::store_mut` under a
stable `ExtensionCacheKey` namespace. The global entry bound and LRU order are
shared across namespaces, and the global logical retained-byte bound applies
across those same entries. A caller's limits are true upper bounds for the
whole executor rather than per-backend multipliers.

Backends must include every field that changes plan or workspace identity in
the discriminator and should retain the unhashed identity in the typed value
when a hash is used. They must provide the logical bytes retained by the cache
entry at insertion, or use dynamic retained-byte accounting when the value can
grow. `FftExecutor::cache_stats` aggregates all backend namespaces, and
`clear_cache` removes them all.

## CPU RustFFT namespace

The CPU adapter owns the private `rustfft-plans` namespace. Its exact plan key
contains transform length, forward/inverse direction, and scalar dtype (`f32`
or `f64`). The typed entry retains the exact key to reject discriminator hash
collisions before reuse. The known retained-byte estimate covers the key and
cache-owned `Arc` handle; RustFFT's opaque internal allocations cannot be
reported and are intentionally excluded.

This namespace is an implementation detail. Non-CPU backends use distinct
names for vendor plans and workspaces and do not depend on RustFFT types.

## CubeK Metal compilation cache

The CubeK adapter does not insert a synthetic plan in `FftPlanCache`: CubeK
does not expose a reusable vendor-plan object. CubeCL's configured client owns
the compiled-kernel cache used by repeated launches. The caller-owned FFT cache
therefore remains empty for this backend, while its capacity and statistics
continue to describe entries actually owned through `FftExecutionCache`.

## Extension requirements

A new FFT backend implementation must:

1. implement `FftBackend` (`tenferro_fft::provider::FftBackend`) in the crate
   that owns the backend integration;
2. validate that the input placement and layout are supported without moving
   the tensor;
3. consume only validated request facts from `FftPlanSpec`;
4. use a backend-specific typed cache namespace for reusable plans/workspaces;
5. supply stable keys and retained-byte accounting; and
6. test repeated caller-owned reuse, runtime-owned reuse, eviction/clear/stats,
   unsupported placement, and absence of implicit transfer.

GPU-specific kernel, stream, and device-resource rules remain governed by
[GPU Backend Design](./gpu-backend-design.md).
