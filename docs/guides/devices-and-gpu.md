# Devices and GPU

tenferro follows the PyTorch convention: no implicit CPU/GPU transfer. A tensor
must already live on the device required by the backend operation.

CUDA is a backend/device choice, not a separate tensor type. The same
concrete, eager, and traced APIs can run supported CUDA operations when tensors
are explicitly uploaded and execution uses the owning CUDA engine.

CUDA support targets NVIDIA CUDA. Metal execution is a first slice behind the
`metal` feature (issue #2402, design `docs/design/metal-backend.md` in
`tensor4all-meta`): it serves f32 and Complex32 elementwise work and refuses
everything else with a typed error naming the slice that serves it. WebGPU is
not provided: `tenferro-gpu` has no `webgpu` feature or WebGPU upload API.
AMD/ROCm is not a supported execution path either: `tenferro-gpu` has the `rocm`
engine skeleton of issue #3013 slice 1 (device discovery and selection, storage,
explicit transfers and synchronisation over the crates.io HIP runtime), but no
tensor operation executes on an AMD device yet.
`tenferro-linalg` has a `rocm` feature (issue #2489, M3) that loads the ROCm
solver and BLAS libraries at run time through `tlinalg-gpu` and adds
`tenferro_linalg::gpu_provider`, a run-time vendor query: it reports, for the
`cuda` and `rocm` features that were built, whether that vendor's libraries load
and a device is usable, and why a vendor was or was not chosen. The two features
are additive; a request for one vendor is never rerouted to the other.
Since M4 the same feature also has `tenferro_linalg::rocm_contract::contract`, a tensor-free
two-operand `einsum` through rocBLAS GEMM on host slices. It is the GEMM fallback, not hipTensor
(hipTensor is installed with ROCm 7.2.1 but exits at load on gfx1150), and it is not reached from
`tenferro-einsum` ([tensor4all/tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs)): that needs the ROCm engine of M1/M2.
The device tests of both routes (`tenferro-linalg/tests/rocm_fft.rs`, `rocm_contract.rs`) are
`#[ignore]`d in the GPU-less lanes and run on a real AMD device by
`python3 scripts/ci/run_profile.py rocm-device`. The Slurm procedure for the measurement
machines is `scripts/ci/rocm_device.sbatch <full-sha>`: it makes a clean clone at a commit on
`main`, a release tag or `redesign/one-route`, checks the gfx target (`gfx1150` evo or
`gfx1151` EVO-X2) and the required ROCm libraries, runs the profile, and keeps `record.json`
with the log. A missing library stops the job instead of skipping tests. The record carries
the head SHA, clean-clone and worktree state, gfx target, build-env guard result, per-test
results, nextest summary and the ROCm libraries the loader opened; it is the per-release
evidence the release check reads (issue #3014). `CI ROCm device` (`CI_rocm.yml`, dispatched
when a `rocm-gfx1150` runner is registered) remains equivalent. Before/after timings of the
ROCm path use the separate `scripts/ci/rocm_device_timing.sbatch`, which builds both commits
in one job and alternates the runs.

Probe before constructing an engine. `tenferro_gpu::cuda::gpu_available()`
answers whether a CUDA device is usable without reaching the driver's entry
points, and `cuda_devices()` and `CudaEngine::open` then return a typed error on
a host whose driver library cannot be loaded. A binary that offers several
backends probes each one first and constructs only the backend whose probe
answered yes: an unanswered probe is a reported condition (a message and a
non-zero exit), never a panic.

The optional XLA/PJRT path is separate from these tensor backends. It lowers
static-shaped traced programs to StableHLO in `tenferro-xla` and loads PJRT
plugins at runtime. See [XLA and PJRT](xla.md).

For the CUDA execution shapes — one caller-held engine per device, and pinned
host↔device transfers whose completion the caller decides when to wait for —
see [CUDA engines and pinned transfers](engines-and-transfers.md).

## CUDA allocator and sharing memory with PyTorch

CUDA defaults to the VMM caching allocator (`vmm`). Freed tensor and workspace
blocks remain cached for reuse; dropping tensors does not necessarily return
that memory to other libraries in the same process.

In [issue #3030](https://github.com/tensor4all/tenferro-rs/issues/3030),
Fanerst reported on December 13 at 11:14 that an RTX 5090 run retained about
25 GiB in the VMM caching allocator. When torch was used afterward in the same
process, its second call ran out of GPU memory (OOM). These are reported
measurements, not a guarantee of the amount retained on other workloads or GPUs.

Before handing GPU memory to torch or another library:

- Drop tensors and other buffers that are no longer needed, then call
  `engine.runtime().trim_pool(0)?` on the owning CUDA engine to release idle
  cached pages. This does not free live allocations. Under `vmm`, a nonzero
  `keep_bytes` is unsupported.
- Alternatively, set `TENFERRO_CUDA_ALLOCATOR=pool` **before opening the CUDA
  runtime/engine** to restore the previous stream-ordered `CUmemoryPool`
  allocator. This is an allocator opt-out, not a guarantee against OOM: the
  pool also retains idle memory, and `trim_pool(0)` can be used to release it.

Unset, empty, or whitespace-only `TENFERRO_CUDA_ALLOCATOR` selects `vmm` with a
one-warning fallback to `pool` if VMM support cannot be established. Explicit
`TENFERRO_CUDA_ALLOCATOR=vmm` requires VMM support; unknown values are errors.

To size work to the device, `engine.runtime().memory_info()?` returns a
snapshot: `device_free_bytes` and `device_total_bytes` from `cuMemGetInfo`,
and this runtime's `live_bytes`, `pool_used_bytes` and `pool_reserved_bytes`.
The free figure covers the whole device, including other processes and other
runtimes, and can change at any moment. It does not count the idle bytes this
runtime's allocator has reserved (`pool_reserved_bytes - pool_used_bytes`),
which this runtime can reuse.

### Sharing a device, or alternating with torch

tenferro and torch each keep the device memory they free cached for their own
reuse, whether they share one process or run in two. When they take turns on
one GPU, hand the cache back before the other library's turn, in both
directions:

- After tenferro's work, drop the tensors that are no longer needed and call
  `engine.runtime().trim_pool(0)?`, tenferro's counterpart of
  `torch.cuda.empty_cache()`.
- After torch's work, call `torch.cuda.empty_cache()`, so that tenferro can use
  the memory torch cached.

[artensor](https://github.com/Fanerst/artensor)'s tenferro backend does the
first step in `Backend.empty_cache()`, exposed in Python as
`artensor.tenferro_backend.empty_cache()`; see its
[GPU memory notes](https://github.com/Fanerst/artensor/blob/main/tenferro_backend/README.md#gpu-memory).

[Measured](https://github.com/tensor4all/tenferro-rs/issues/3030#issuecomment-7700385286)
on a 32 GB RTX 5090 with tenferro 0.14 and torch 2.14.1, on artensor's 30-qubit
circuit benchmark in complex64 (reported measurements, not reproduced in CI):

- With both steps, torch and tenferro alternated in one process for three
  rounds in either order. Without the tenferro step, torch's second call ran
  out of memory.
- The trim cost tenferro about 0.04 s per call: 0.63 s instead of 0.59 s, most
  of it spent mapping memory again on the next call. The trim itself took about
  33 ms for 6 GiB.
- `TENFERRO_CUDA_ALLOCATOR=pool` is no substitute on a card this size: running
  alone, the pool ran out of memory in one of nine calls of the same benchmark.

Mapping memory again costs more on some systems. On an A100 80GB with driver
535, the same benchmark took 2.02 s per call instead of 1.46 s with the trim
(measured for the pull request that added this section), so measure it where a
trim would run often.

`TENFERRO_CUDA_POOL_RELEASE_MIB` sets only the `pool` allocator's idle-memory
budget. Under `vmm` it is ignored, with one warning per process when a runtime
opens with it set.

## Provider Matrix

| Provider | Status | Feature | Notes |
| --- | --- | --- | --- |
| CPU | Supported | none (faer is always compiled in) | Host execution |
| CUDA | Supported | `cuda` | Native NVIDIA CUDA through the `t4a-cuda-kernels` catalogue plus CUDA libraries |
| Metal | First slice (f32, Complex32; elementwise) | `metal` | `tenferro_gpu::metal`, one shared CPU/Metal allocation domain per context |
| WebGPU | Not provided | None | No backend or transfer quickstart |
| ROCm | Not supported for execution (storage, transfers and a capability query only) | `rocm` on `tenferro-gpu` and `tenferro-linalg` | `tenferro-gpu`'s engine skeleton enumerates devices, owns a HIP runtime and moves tensors explicitly; run-time-loaded rocBLAS/rocSOLVER through `tlinalg-gpu`; `gpu_provider` reports availability; no tensor op dispatches to it |

## Metal

Metal needs no upload for an operation to read a tensor: a `MetalContext` owns
one shared allocation domain, so its allocations are host-visible and the CPU
and the GPU address the same memory. `MetalContext::upload` and `download` are
the explicit copies that cross that boundary, both counted in
`MetalContext::stats()`. `MetalEngine::capabilities()` reports the operation and
dtype rows this slice serves; `tenferro_gpu::metal::metal_capabilities()` is the
same table without a device.

The same context hands out a `CpuEngine` bound to that domain
(`MetalContext::cpu_engine`), so f64 and Complex64 work runs on the CPU over the
same tensors: the Metal engine refuses those dtypes with an error naming that
engine, and nothing is copied and nothing falls back silently.

Metal has no contraction yet. `matmul`, `dot_general` and their `_into` forms
return `Unsupported`, whatever the dtype, `Dest` mode, conjugation or
destination layout, and an `_into` refusal leaves the destination untouched and
submits nothing to the GPU. In the capability table an allocating row does not
imply destination support: `write_output`, `strided_output` and `accumulation`
are separate axes, and no Metal row claims them. The elementwise `add_into`,
`sub_into`, `mul_into`, `div_into`, `neg_into` and `conj_into` accept a compact
owned destination of the same context, through a result-sized shared temporary
that the CPU copies into the destination; they do not write it natively.

Nothing links Metal, MetalPerformanceShaders or Accelerate at build time. The
frameworks are opened with `dlopen` on first use, and a host without them gets
`MetalError::Unavailable` instead of a link failure, so one binary runs on macOS
with and without a usable device.

## Transfer Model

| Boundary | What happens |
| --- | --- |
| CPU tensor to CUDA backend | Upload first with `tenferro_gpu::cuda::upload_tensor` |
| Another library's CUDA allocation | Import it without a copy, read-only, with `CudaEngine::import_dlpack` (DLPack 1.x, compact column-major) |
| CUDA tensor to CUDA backend | Runs on CUDA for supported op/dtype combinations |
| CUDA tensor to CPU backend | `Result`-returning CPU backend ops fail; download first |
| GPU tensor to host inspection | Direct host slice APIs return `Error::RuntimeState`; download first |
| Unsupported CUDA op or dtype | Error, not silent CPU fallback |
| CPU tensor to Metal backend | `MetalContext::upload` copies once into a shared allocation |
| Metal tensor to Metal backend | Launches read the shared allocation in place; no copy |
| Metal tensor to CPU backend | Runs on the paired `CpuEngine` over the same allocation |
| Metal f64 or Complex64 operand | Typed `Unsupported` naming the paired `CpuEngine` |

Keep tensors on one GPU provider across a GPU workload. Download only when the
host needs to inspect values or hand data to CPU-only code.

`TensorStructural::to_contiguous_read` follows the same rule. A CUDA backend
may copy a CUDA view into compact CUDA memory, and host code may copy a host
view into compact host memory, but tenferro does not use that copy as a hidden
CPU/GPU transfer.

CUDA transfers make one host-side copy at most. `upload_tensor` borrows the
host tensor, so the runtime copies it once into a staging buffer before queueing the
device write; the call returns without waiting, and the host tensor can be
changed or dropped immediately. `download_tensor` has the driver copy straight
into the vector the returned host tensor owns and waits for that copy.
`download_tensor_into` is the blocking alternative for repeated readback: it
copies into a caller-owned `Vec<T>` and hands it back, so a loop that reads the
same size back reuses one pageable allocation instead of paying first-touch
page faults per call (a `bool` destination is rejected; use `download_tensor`
to decode). For a one-off download the pageable routes allocate fresh host
memory; the pinned and asynchronous routes (`upload_pending`/`download_pending`
with a reusable `PinnedHostBuffer`) avoid the pageable transport for large
payloads when the caller can wait later.

## Eager GPU Synchronization

Eager GPU execution submits work immediately and returns a provider-resident
`Tensor` handle. Normal kernel launches do not imply host synchronization after
every op. Subsequent GPU ops can consume the returned handle on the same
backend stream or queue.

The host waits when a value is downloaded or otherwise inspected on the host.
Some library-backed operations also synchronize internally when they must read
device-side status.

Use `ExecutionEngine::synchronize` on the caller-held engine when code needs
an explicit host-side barrier, including after an eager session releases its
engine borrow. Import `tenferro_runtime::ExecutionEngine` to call
`engine.synchronize()?`. CPU work is already complete; a `CudaEngine` waits for
its stream and retires pending runs. Direct CUDA code can also call the
lower-level `engine.runtime().synchronize()` barrier. See
[CUDA engines and pinned transfers](engines-and-transfers.md).

For a time-axis diagram, see [Execution Models](execution-models.md).

### Eager strided reads and output reuse

`s.transpose(&x, &[1, 0])` on a CUDA-resident eager tensor returns an `EagerTensor` that
reads as a strided view. CUDA elementwise operations may gather a permuted, offset, broadcast
or reversed operand once into a compact device buffer of the same placement, on the eager and
the direct route alike; the operation registry states the layout handling per operation.

`EagerSession::{add,sub,mul,div}_into(&x, &y, dest)` and `{neg,conj}_into(&x, dest)` are the
eager output-reuse forms of those operations: they write into a caller-owned, preallocated
`Tensor` (device-resident for a CUDA session) without allocating a result. They follow the
concrete `_into` contract (shared dtype, `Dest::Overwrite` only). While gradient recording is
enabled they reject tracked operands or an active trace capture, because a caller-owned
destination has no place in the reverse graph; under `no_grad` such operands are plain values.
On compact operands a call allocates no result and copies no operand. An integer division by
zero is reported as a numerical failure and leaves the destination contents unspecified.
Other eager operations return fresh values; see the
[operation registry](../spec/generated/api-ops.md).

## CUDA Quickstart

<!-- snippet-source: crates/tenferro-gpu/examples/cuda_quickstart.rs -->
```rust
use tenferro_gpu::{
    cuda::cuda_devices, cuda::download_tensor, cuda::gpu_available, cuda::upload_tensor,
    cuda::CudaEngine,
};
use tenferro_tensor::{Tensor, TensorElementwise, TensorRead, TensorStructural, TensorWrite};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Probe before anything reaches the driver, so a host without a usable CUDA driver reports
    // the condition instead of unwinding inside `cudarc` (#2401).
    if !gpu_available() {
        eprintln!(
            "cuda_quickstart: no usable CUDA driver or device; probe with \
             `tenferro_gpu::cuda::gpu_available()` before constructing an engine"
        );
        std::process::exit(1);
    }

    let Some(device) = cuda_devices()?.into_iter().next() else {
        return Ok(());
    };

    let mut backend = CudaEngine::open(device.id())?;
    let cpu_a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let cpu_b = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap();

    let gpu_a = upload_tensor(backend.runtime(), &cpu_a)?;
    let gpu_b = upload_tensor(backend.runtime(), &cpu_b)?;
    let gpu_c = backend.add_read(
        TensorRead::from_tensor(&gpu_a),
        TensorRead::from_tensor(&gpu_b),
    )?;
    let cpu_c = download_tensor(backend.runtime(), &gpu_c)?;

    assert_eq!(cpu_c.as_slice::<f64>().unwrap(), &[4.0, 6.0]);

    let mut gpu_reuse = upload_tensor(backend.runtime(), &cpu_c)?;
    backend.copy_read_into(
        TensorRead::from_tensor(&gpu_c),
        TensorWrite::from_tensor(&mut gpu_reuse),
    )?;
    let copied = download_tensor(backend.runtime(), &gpu_reuse)?;
    assert_eq!(copied.as_slice::<f64>().unwrap(), &[4.0, 6.0]);
    Ok(())
}
```
<!-- end-snippet-source -->

Compile-check the example without requiring a GPU:

```bash
cargo check -p tenferro-gpu --features cuda --example cuda_quickstart
```

Run it on a configured CUDA machine:

```bash
CUDA_PATH=/usr/local/cuda-12.6 \
LD_LIBRARY_PATH=$CUDA_PATH/lib64:$LD_LIBRARY_PATH \
  cargo run -p tenferro-gpu --features cuda --example cuda_quickstart
```

The runnable tutorial `cuda_tutorial` follows the same minimal workflow
(upload -> one engine call -> download) and asserts `[4.0, 6.0]`. It is
compiled and archived on the non-GPU CUDA lane, then executed with
`TENFERRO_REQUIRE_CUDA=1` on the trusted GPU lane and the supported legacy
manual GPU lane. Ordinary CPU tutorial CI never requires a CUDA device; the
CUDA tutorial is the hardware-gated artifact described in the tutorial index.

```bash
cargo build -p tenferro-tutorial-code --no-default-features \
  --features cuda --bin cuda_tutorial
```

The example downloads the result back to CPU and asserts the expected values.
An extension reaches the CUDA driver through the public `CudaEngine::with_raw`
and `cuda::raw` scope described in the
[GPU backend design](../design/gpu-backend-design.md#operation-crate-interop-boundary).

`TensorStructural::copy_read_into` can reuse an already allocated CUDA
destination. Both operands may be arbitrary-stride region views at a nonzero
offset inside a larger allocation: each side is described by its own extents,
strides, and offset, so a block region is read and written in place instead of
being canonicalized into scratch first. A permutation whose axis fusion reduces
to a single 2D transpose (a rotation of a square leading pair at any rank, and
the plain 2D transposes) runs on the native tiled transpose kernel, which is
coalesced on both operands and keeps the live page set bounded; when a fused
extent needs more blocks than a grid dimension allows, the kernel widens its
tile instead of falling back to a flat pass (issue #1891). Every other numeric
dtype layout uses the cuTENSOR permutation path, which is the bandwidth-bound
optimum there. A complex operand is planned through its real view with a real
`alpha = 1`, so the scaling multiply is exact and cannot turn `(inf, finite)`
into `(inf, NaN)` (issue #1891). A `NaN` payload may still be canonicalized.
Reversed and broadcast sources, which cuTENSOR descriptors cannot represent, use
the native copy, and a compact 2D/3D transpose into a row-major compact
destination uses the tiled transpose kernel there. The source and destination
must be distinct allocations.

`Engine::axpby_read_into_accum` keeps the documented compact
destination contract, and consumes an arbitrary-stride or offset `x` through
one native strided-source pass rather than canonicalizing it; a compact `x`
still runs the single cuBLAS `geam` call.

`Engine::vdot_read` is one cuBLAS conjugate dot (`cublasDdot`/`cublasSdot` for the
real widths, `cublasZdotc`/`cublasCdotc` for the complex ones) over the operands'
compact spans, with the result written on the engine's stream: no conjugation
copy, no full product tensor and no separate reduction launch. An owned operand is
already a compact span; a strided, offset or wide-rank view keeps the same staging
copy it took before. The element count travels as cuBLAS's 32-bit length, so a dot
longer than `i32::MAX` elements is refused with a typed `Unsupported` error instead
of being wrapped (issue #2624).

The CUDA raw session exposes `Session::fill_zero_write`, the `beta = 0`
reset for storage the caller owns. It never reads the previous contents, so a
stale `NaN`/`Inf` cannot survive and `-0.0` is normalized to `+0.0`, which
`0 * y` cannot promise. A compact destination (including an offset region
view) is filled by one stream-ordered memset; a strided region view runs one
native fill kernel and leaves every element outside the region untouched.

## CUDA and NVIDIA library compatibility

“Supported” below is tenferro's runtime contract. “Loader ABI” only means the
loader probes that soname and required symbols; it does not make every library
with that soname, or a complete CUDA 11 stack, supported. “CI-tested” records
the package family or exact archive used by the current GPU workflows.

| Component | Supported runtime contract | Loader ABI | CI-tested setup | Override |
| --- | --- | --- | --- | --- |
| NVIDIA driver API | CUDA 12.6.2 minimum; tenferro compiles against CUDA 12.8 `cudarc` bindings and resolves driver/NVRTC functions dynamically against the loaded stack | Loaded dynamically through `cudarc`; the selected NVRTC must not be newer than the driver API | RunPod accepts 12.6-or-newer drivers and selects a matching 12.6 or 12.8 runtime tier | System driver; no tenferro override |
| CUDA runtime and NVRTC | 12.6.2 baseline; 12.8 full-capability tier | CUDA 12.x runtime/NVRTC libraries | `cuda-cudart-12-4`/`cuda-nvrtc-12-4` and `cuda-cudart-12-8`/`cuda-nvrtc-12-8` runtime trees | `CUDA_PATH`, `LD_LIBRARY_PATH` |
| cuTENSOR | CUDA 12 build using the v2 API; on compute capability 7.0, use 2.1.x because tenferro rejects 2.2 and newer on that GPU | `libcutensor.so.2`, then `libcutensor.so` | cuTENSOR `2.6.0.4` CUDA 12 archive | `TENFERRO_CUTENSOR_PATH` |
| cuBLAS | CUDA 12 library matching the selected runtime tier | `libcublas.so.12`, then `libcublas.so` | `libcublas-12-4` and `libcublas-12-8` package families; patch version follows NVIDIA's package repository | `TENFERRO_CUBLAS_PATH` |
| cuSOLVER | CUDA 12 library matching the selected runtime tier | `libcusolver.so.12`, then `.so.11` and unversioned candidates; the `.so.11` probe alone does not make CUDA 11 a supported stack | `libcusolver-12-4` and `libcusolver-12-8` package families; patch version follows NVIDIA's package repository | `TENFERRO_CUSOLVER_PATH` |

The current CI values are defined in
[`ci-cache-publish.yml`](https://github.com/tensor4all/tenferro-rs/blob/main/.github/workflows/ci-cache-publish.yml)
and [`runpod-gpu-test.yml`](https://github.com/tensor4all/tenferro-rs/blob/main/.github/workflows/runpod-gpu-test.yml).
Use NVIDIA's [CUDA compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/)
to map a driver release to the CUDA API levels it supports; tenferro's 12.6.2
minimum can be narrower than NVIDIA's general minor-version compatibility. It
is a *library* floor, not a GPU one: CUDA 12.x supports the same architectures
throughout, and tenferro `dlopen`s cuSOLVER at runtime.

cuSOLVER itself is resolved for its symbols, not version-checked against the
baseline: a library older than 11.7.1 still opens and still provides
`geqrf`/`orgqr`/`syevd`/`gesvd`. Only batched divide-and-conquer eigh needs
`cusolverDnXsyevBatched`, which first ships in cuSOLVER 11.7.1 (CUDA 12.6 Update
2, issue #1852). Those two entry points are loaded optionally, so on an older
cuSOLVER a batch takes the per-matrix `syevd` loop instead of failing, and the
loader says so once when the library opens (issue #2413):

```text
tenferro-linalg: cuSOLVER 11.6.1: batched eigh unavailable, using per-matrix syevd
```

tenferro compiles against CUDA 12.8 `cudarc` bindings, resolves driver
functions dynamically, and gates newer functions using the loaded driver and
NVRTC versions.

Use the installed CUDA root on your machine. If several roots exist, inspect
them first:

```bash
ls -d /usr/local/cuda*
```

If CUDA libraries or cuTENSOR are outside the standard dynamic-linker paths,
set:

```bash
export CUDA_PATH=/usr/local/cuda-12.6
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:/usr/lib/x86_64-linux-gnu/libcutensor/12:$LD_LIBRARY_PATH
export TENFERRO_CUTENSOR_PATH=/usr/lib/x86_64-linux-gnu/libcutensor/12/libcutensor.so.2
export TENFERRO_CUSOLVER_PATH=$CUDA_PATH/lib64/libcusolver.so.12
export TENFERRO_CUBLAS_PATH=$CUDA_PATH/lib64/libcublas.so.12
```

CUDA operations implemented through NVIDIA libraries return typed load or
provider errors when the required library is missing. They do not silently use
a slower native kernel as a CUDA fallback.

Compiled kernel images are kept for reuse across processes, because NVRTC costs
seconds per module where a warm read costs milliseconds. The default directory is
`$XDG_CACHE_HOME/tenferro/t4a-cuda-artifacts`, falling back to
`~/.cache/tenferro/t4a-cuda-artifacts` (`%LOCALAPPDATA%\tenferro\t4a-cuda-artifacts`
on Windows), created with mode 0700 on Unix when the runtime opens. `TENFERRO_CUDA_ARTIFACT_CACHE`
wins over that default, and `none`, `off` or `memory` keep the images in memory
only, which is what a lane that wants a cold compile sets. A directory that cannot
be created falls back to the in-memory behaviour with one warning, so a read-only
home degrades rather than failing an operation.

The directory is bounded: at most 256 MiB of images, and
`TENFERRO_CUDA_ARTIFACT_CACHE_MIB` sets another bound in MiB. The bound is enforced
in two places: an image larger than the whole bound is never published, and after a
publish the directory is trimmed to it, least recently used images first. Trimming
is best effort, like every directory operation: a removal that fails is discarded,
so the directory can stay above its bound, and an image that survived a trim is
still read and served. Setting the bound to `0` therefore stops new images being
published but does not guarantee that the directory is empty: nothing is compiled
again only once the images are actually gone. `CudaRuntime::artifact_dir_stats`
reports what the directory really holds — compare it with
`CudaRuntime::artifact_dir_max_bytes` — and
`CudaRuntime::clear_artifact_dir` is the one call that reports an error when it
cannot empty the directory. `CudaRuntime::artifact_dir_evictions` counts the images
that were actually removed, so a failed trim is not in that number.
`TENFERRO_CUDA_ARTIFACT_CACHE=none` is how a process asks for no persistent
directory. Only files the cache named are ever counted or removed.

On compute capability 7.0, select cuTENSOR 2.1.x with
`TENFERRO_CUTENSOR_PATH`. tenferro rejects cuTENSOR 2.2 and newer because that
combination has returned success with incorrect results.

For XLA/PJRT GPU verification, add the PJRT plugin path separately:

```bash
export TENFERRO_PJRT_GPU_PLUGIN=/path/to/pjrt_c_api_gpu_plugin.so
```

## CUDA Across Tensor Layers

| Tensor model | How CUDA fits |
| --- | --- |
| `TypedTensor<T, R>` | Fixed-dtype runtime tensor with optional compile-time rank; host access still requires explicit download for CUDA buffers. |
| `Tensor` | Main concrete CUDA value for backend execution |
| `EagerTensor` | Wraps CUDA-resident `Tensor` values when an `EagerRuntime` session borrows a `CudaEngine` |
| `TracedTensor` | Graphs can be compiled with `GraphCompiler` and executed by a runtime with registered GPU engines for supported ops |

CUDA coverage is about backend dispatch. It is not the same as AD coverage.

## Coverage

The CUDA backend uses the same concrete, eager, and traced tensor APIs as
the CPU backend. The table below is generated from the CUDA backend capability
descriptor (`tenferro_gpu::cuda::cuda_capabilities()`) for core primitives on
CUDA-resident `Tensor` values, and a test in `tenferro-gpu` renders the table
from the descriptor and fails when this block differs. The descriptor is a
declaration: submitting an operation does not check it, so the table states what
the backend declares, not a gate. See
[the backend capability design note](../design/backend-capability.md). It is not
an autodiff coverage table.

Legend:

- `F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, and `C64` are the current public `Tensor` dtypes.
- Native CUDA dtypes have CUDA implementations for that operation.
- Unsupported descriptor dtypes are semantically valid for the core op catalog
  but declared unsupported on CUDA; the backend is expected to return an error
  for them.
- Dtypes absent from the row are outside the current semantic dtype policy for
  that operation.

<!-- cuda-core-capability:start -->
| Primitive op | Native CUDA dtypes | Unsupported descriptor dtypes | Output dtype | Axis levels for native dtypes |
| --- | --- | --- | --- | --- |
| `add` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `sub` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `mul` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `neg` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `conj` | `F32`, `F64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `div` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `rem` | `F32`, `F64`, `I32`, `I64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `abs` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | `F32->F32`, `F64->F64`, `I32->I32`, `I64->I64`, `C32->F32`, `C64->F64` | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `sign` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `maximum` | `F32`, `F64`, `I32`, `I64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `minimum` | `F32`, `F64`, `I32`, `I64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `compare` | `F32`, `F64`, `I32`, `I64` | `Bool` | `Bool` | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `select` | `F32`, `F64`, `I32`, `I64` | `Bool`, `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `clamp` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `exp` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `log` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `sin` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `cos` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `tanh` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `sqrt` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `rsqrt` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `pow` | `F32`, `F64`, `I32`, `I64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `expm1` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `log1p` | `F32`, `F64` | `C32`, `C64` | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `erf` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `erfc` | none | `F32`, `F64` | none | result Unsupported; read Unsupported; write Unsupported; strided Unsupported; accumulation Unsupported |
| `xlogy` | none | `F32`, `F64` | none | result Unsupported; read Unsupported; write Unsupported; strided Unsupported; accumulation Unsupported |
| `sigmoid` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `silu` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `softplus` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `gelu` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `gelu_tanh` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `dot_general` | `F32`, `F64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Native; strided FallbackCopy; accumulation Native |
| `reduce_sum` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `reduce_sum_squares` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `reduce_prod` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `reduce_max` | `F32`, `F64`, `I32`, `I64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `softmax` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `softmax_vjp` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `norm_row` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `norm_row_vjp_input` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `norm_row_vjp_params` | `F32`, `F64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `reduce_min` | `F32`, `F64`, `I32`, `I64` | none | same as input | result Native; read FallbackCopy; write Unsupported; strided Unsupported; accumulation Unsupported |
| `rng_split` | none | `I32` | none | result Unsupported; read Unsupported; write Unsupported; strided Unsupported; accumulation Unsupported |
| `rng_fold_in` | none | `I32` | none | result Unsupported; read Unsupported; write Unsupported; strided Unsupported; accumulation Unsupported |
| `rng_uniform` | none | `F32`, `F64`, `C32`, `C64` | none | result Unsupported; read Unsupported; write Unsupported; strided Unsupported; accumulation Unsupported |
| `rng_normal` | none | `F32`, `F64`, `C32`, `C64` | none | result Unsupported; read Unsupported; write Unsupported; strided Unsupported; accumulation Unsupported |
| `rng_integer` | none | `I32`, `I64` | none | result Unsupported; read Unsupported; write Unsupported; strided Unsupported; accumulation Unsupported |
<!-- cuda-core-capability:end -->

Regenerate the block above with
`TENFERRO_WRITE_CAPABILITY_DOCS=1 cargo test -p tenferro-gpu the_guide_table_is_rendered`;
without that variable the same test fails when the block and the descriptor
disagree.

CUDA dot conjugation flags are accepted for all four supported scalar dtypes:
`F32`/`F64` conjugation is the identity, while `C32`/`C64` conjugate the
selected operands. `dot_general_read_into` and `dot_general_read_into_accum`
write an owned compact `Tensor` destination directly through cuTENSOR, including
the overwrite, accumulate and scaled modes with conjugation flags. A strided or
offset destination view is admitted up to `t4a_cuda_kernels::MAX_RANK` modes
(25 in the pinned catalogue): the product lands in a same-device compact scratch
of the destination's shape and one `ContiguousToView` launch writes the region,
so nothing transfers to the host. The limit belongs to that scratch-to-view copy
ABI, not cuTENSOR contraction; a wider destination view returns `Unsupported`
with its rank and the supported limit before any operand is staged or output
modified. Use an owned `Tensor` destination (or the allocating dot entry)
instead; owned outputs are not subject to this copy-ABI ceiling. Host
destinations, foreign allocations, read-only storage and non-contraction dtypes
(`I32`, `I64`, `Bool`) are refused explicitly before staging or writing. The
capability table records direct owned writes as `write_output: Native` and view
copies as `strided_output: FallbackCopy`.

Additional CUDA coverage outside the core descriptor is tracked below; these
operation families are not modeled by the backend capability descriptor.

| Operation or family | CUDA dtype support | Notes |
| --- | --- | --- |
| Allocation, upload, download | `F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, `C64` | Explicit CPU/GPU transfer only |
| `reshape` | `F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, `C64` | Metadata-only shape change |
| `transpose`, `broadcast_in_dim`, `extract_diagonal`, `embed_diagonal`, `tril`, `triu` | `F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, `C64` | Structural tensor operations; CUDA `F32`/`F64`/`C32`/`C64` transpose uses cuTENSOR permutation, and the triangular masks read transposed, offset and negative-stride views through their own layout |
| checked `convert`, explicit `cast` | All CPU-supported pairs among `F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, `C64` | `convert` remains restricted by the public promotion lattice; explicit `cast` supports lossy narrowing, real-component projection, zero-imaginary injection, integer conversion, and nonzero Bool truthiness. Fallible real/complex-to-integer casts validate on device and return the same typed errors as CPU |
| `gather` | operand `F32`, `F64`, `I32`, `Bool`, `C32`, `C64`; indices `F32`, `F64`, `I32`, or `I64` | Complex and `Bool` index tensors; `I64` operands are not implemented |
| `scatter` | operand/update `F32`, `F64`, `C32`, `C64`; indices `F32`, `F64`, `I32`, or `I64` | Add-scatter semantics; complex and `Bool` index tensors and integer/`Bool` operands are not implemented |
| `slice`, `pad`, `concatenate`, `reverse` | `F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, `C64` | Dense structural/indexing operations |
| `to_contiguous_read` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | Same-device canonicalization of owned tensors and arbitrary valid CUDA views; CUDA `F32`/`F64`/`C32`/`C64` nonnegative-stride canonicalization uses cuTENSOR permutation, while negative-stride views use the native CUDA structural copy because cuTENSOR does not represent that layout; `Bool` is an explicit current limitation |
| `copy_read_into` | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` | The source and destination may be any valid regions of this runtime (including offsets, negative strides and ranks above 8); the destination must be non-overlapping and is written in place. Wide non-flat copies use device-resident geometry, without tensor-sized staging or host transfer; source and destination allocations must not alias |
| `dynamic_slice` | input `F32`, `F64`, `I32`, `Bool`, `C32`, `C64` with starts `F32`, `F64`, `I32`, or `I64` | Complex and `Bool` start tensors; `I64` inputs are not implemented |
| `dynamic_update_slice` | operand/update `F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, `C64` with starts `F32`, `F64`, `I32`, or `I64` | StableHLO window write into a compact operand copy; a strided update and a compact offset starts view are read in place |
| `cholesky`, `triangular_solve`, `lu`, `svd`, `qr`, `eigh`, `solve` | `F32`, `F64`, `C32`, `C64` | cuSOLVER/cuBLAS-backed; integer and `Bool` dtypes are not implemented |
| `full_piv_lu`, `full_piv_lu_solve`, `full_piv_lu_truncated` | No CUDA implementation | Returns an error |
| General `eig` | No CUDA implementation | cuSOLVER does not provide LAPACK `dgeev`-style general eigendecomposition; download to CPU explicitly |
| AMD/ROCm | No supported execution backend | No tensor operation runs on an AMD device; `tenferro-gpu`'s `rocm` feature serves device discovery, storage and explicit transfers only, and `tenferro-linalg`'s `rocm` feature loads rocBLAS/rocSOLVER and reports availability through `gpu_provider` |

If cuTENSOR, cuSOLVER, or cuBLAS are installed outside normal dynamic-linker
paths, set `TENFERRO_CUTENSOR_PATH`, `TENFERRO_CUSOLVER_PATH`, or
`TENFERRO_CUBLAS_PATH`.
