# FFT (extension)

`tenferro-fft` is the FFT extension package for tenferro. It is an extension
crate imported directly alongside `tenferro-runtime` or `tenferro-tensor`.
Every transform has the same name and options on three layers: concrete
non-AD execution uses `FftOps` (`x.fft(exec)`, `x.fft_with(&opts, exec)`; the
receiver is any `Tensor`, `TensorRead`, `TypedTensor<T>`, or
`TypedTensorView<T>`); eager execution uses `EagerFftOps` on the session
borrowed inside `EagerRuntime::with_eager_session` behind `autodiff`
(`sess.fft(&x)`, plus the consuming `sess.fft_in_place(x, &opts)`); traced
graphs use `TracedFftOps` on `TracedTensor` (`t.fft()`). The generated
[operation registry](../spec/generated/api-ops.md#fft) states the dtypes,
layout handling, errors, and omissions of each transform.

CPU transforms use RustFFT by default and can select FFTW at runtime. The
CUDA path uses cuFFT. WebGPU, Metal, and
the Apple shared CPU/Metal path are not provided today; see
[Devices and GPU](devices-and-gpu.md). The public API is ordinary Rust trait methods, so most users do not need to
work with the lower-level extension machinery directly.

## Setup

When working from a local checkout, use paths that match your project layout.
For a scratch crate created directly inside the `tenferro-rs` checkout, include
an empty `[workspace]` table:

```toml
[workspace]
```

Then add the dependencies:

```toml
[dependencies]
num-complex = "0.4"
tenferro-runtime = { path = "../crates/tenferro-runtime" }
tenferro-tensor = { path = "../crates/tenferro-tensor" }
tenferro-cpu = { path = "../crates/tenferro-cpu" }
tenferro-ad = { path = "../crates/tenferro-ad" }
tenferro-fft = { path = "../crates/tenferro-fft", features = ["autodiff"] }
```

Concrete and graph-only users can omit `tenferro-ad` and the `autodiff`
feature. Enable `tenferro-fft`'s `autodiff` feature when registering FFT AD
rules. `rustfft` is pulled in automatically by `tenferro-fft`, and the first
local build can take a few minutes on a fresh machine.

For FFTW on CPU, enable the `fftw` feature and install both FFTW 3 precisions.
Load the provider with `Fftw::load` and select it on your CPU engine with
`Fftw::install`. The [crate README](https://github.com/tensor4all/tenferro-rs/blob/main/crates/tenferro-fft/README.md)
shows a complete setup, threading options, and licensing terms.

Loading the FFTW provider calls `fftw_make_planner_thread_safe`, so FFTW's own
lock serializes all FFTW planning in the process, other libraries' included;
tenferro installs no planner hooks. This needs FFTW 3.3.6 or later with its
threading library. Without it, tenferro still serializes its own planning, but
other libraries must not plan with FFTW concurrently with tenferro. FFTW's
planner thread count is process-wide: concurrent FFTW planning by other code
with an explicit thread count, in the same process as tenferro, is
unsupported. The `Fftw::load` documentation describes both limits.

For CUDA cuFFT execution from released packages, enable the CUDA feature on
both the FFT extension and its provider:

```toml
[dependencies]
tenferro-fft = { version = "0.11", features = ["cuda"] }
tenferro-gpu = { version = "0.11", default-features = false, features = ["cuda"] }
```

The CUDA provider needs a compatible NVIDIA toolkit and driver. Set
`CUDA_PATH` to the toolkit root used by NVRTC and include its `lib64`
directory (plus any separately installed CUDA vendor-library directories) in
`LD_LIBRARY_PATH`. cuFFT is loaded by `tenferro-fft`, not `tenferro-gpu`; use
`TENFERRO_CUFFT_PATH` for an optional ordered, colon-separated list of explicit
library paths:

```bash
export CUDA_PATH=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}"
export TENFERRO_CUFFT_PATH=/opt/cuda/lib64/libcufft.so.11:/opt/cuda/lib64/libcufft.so.10
```

The loader tries non-empty `TENFERRO_CUFFT_PATH` entries in order, then falls
back to `libcufft.so.11`, `libcufft.so.10`, and `libcufft.so`. This covers
CUDA 12/cuFFT 11 and CUDA 11/cuFFT 10 installations. A path that
cannot be opened is skipped so a later override or default can work; if no
candidate can be loaded, or a loaded library cannot provide the required
cuFFT symbols, the operation returns a typed provider/load error. This lookup
fallback is only for finding cuFFT: it never selects CPU execution or performs
an implicit transfer.

## Current API

The API mirrors the common PyTorch and JAX FFT families:

| Operation family | Purpose |
| --- | --- |
| `fft`, `ifft` | one-axis complex-to-complex transforms; real input may be promoted to complex output |
| `rfft`, `irfft` | one-axis real-to-complex and complex-to-real transforms |
| `fftn`, `ifftn` | multidimensional complex transforms |
| `rfftn`, `irfftn` | multidimensional real/half-spectrum transforms |

The one-axis transforms take `FftOptions { n, axis, norm }`: an optional
transform length `n`, a signed `axis` (default `-1`, the last axis), and an
`FftNorm` value. The multidimensional transforms take
`FftnOptions { shape, axes, norm }`; empty `axes` (the default) selects every
axis, as in NumPy. Options are built with setters, for example
`FftOptions::default().axis(0).norm(FftNorm::Ortho)`. Negative axes are
normalized relative to the input rank. The normalization modes are:

| Mode | Behavior |
| --- | --- |
| `FftNorm::Backward` | forward unscaled, inverse scaled by `1 / n` |
| `FftNorm::Forward` | forward scaled by `1 / n`, inverse unscaled |
| `FftNorm::Ortho` | forward and inverse scaled by `1 / sqrt(n)` |

`Backward` is the default and matches NumPy, PyTorch, and JAX.

### CUDA concrete execution

The CUDA path is explicit: upload a host tensor, run `rfft` with a CUDA
execution session, verify that the result is still CUDA-resident, synchronize,
and download only when host assertions are needed. The complete runnable
example is the source of truth for this guide:

<!-- snippet-source: docs/tutorial-code/src/bin/cuda_fft.rs -->
```rust
//! Explicit CUDA cuFFT execution with host/device transfers at visible boundaries.

use num_complex::Complex32;
use tenferro_fft::FftOps;
use tenferro_fft::FftOptions;
use tenferro_gpu::cuda::{cuda_devices, download_tensor, gpu_available, upload_tensor, CudaEngine};
use tenferro_tensor::{DType, MemoryKind, Tensor, TensorRead};

const TUTORIAL_SKIP_MARKER: &str = "TENFERRO_TUTORIAL_SKIP:";

fn skip_or_fail(
    require_cuda: bool,
    reason: impl std::fmt::Display,
) -> Result<(), Box<dyn std::error::Error>> {
    let reason = reason.to_string();
    if require_cuda {
        return Err(std::io::Error::other(format!(
            "CUDA FFT tutorial requires CUDA assertions, but {reason}"
        ))
        .into());
    }

    eprintln!("{TUTORIAL_SKIP_MARKER} CUDA FFT tutorial skipped: {reason}");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let require_cuda = std::env::var("TENFERRO_REQUIRE_CUDA")
        .map(|value| value == "1")
        .unwrap_or(false);
    if !gpu_available() {
        return skip_or_fail(require_cuda, "no usable CUDA device is available");
    }

    let devices = match cuda_devices() {
        Ok(devices) => devices,
        Err(error) => {
            return skip_or_fail(
                require_cuda,
                format!("CUDA device enumeration failed: {error}"),
            );
        }
    };
    let Some(device) = devices.into_iter().next() else {
        return skip_or_fail(
            require_cuda,
            "CUDA reported available but device enumeration returned no devices",
        );
    };

    // Keep one engine for the upload, FFT, synchronization, and download.
    let mut engine = CudaEngine::open(device.id())?;
    let host = Tensor::from_vec_col_major([4], vec![1.0_f32, 2.0, 3.0, 4.0])?;
    let gpu_input = upload_tensor(engine.runtime(), &host)?;

    let input_read = TensorRead::from_tensor(&gpu_input);
    assert_eq!(input_read.backend_family(), Some("cuda"));
    assert_eq!(input_read.placement().memory_kind, MemoryKind::Device);
    let input_domain = input_read
        .allocation_domain()
        .ok_or("uploaded tensor has no CUDA allocation domain")?;

    // FFT execution consumes the already uploaded tensor; it does not transfer it.
    let spectrum = gpu_input.rfft_with(&FftOptions::default().axis(0), &mut engine)?;

    // Check residency before crossing the explicit device-to-host boundary.
    let spectrum_read = TensorRead::from_tensor(&spectrum);
    assert_eq!(spectrum_read.backend_family(), Some("cuda"));
    assert_eq!(spectrum_read.placement().memory_kind, MemoryKind::Device);
    assert_eq!(spectrum_read.allocation_domain(), Some(input_domain));
    assert_eq!(spectrum.dtype(), DType::C32);
    assert_eq!(spectrum.shape(), &[3]);

    // The cuFFT execution runs inside the engine's raw scope: the bound
    // stream is synchronized before the scope returns, while a fresh
    // scope-scoped work area and the input/output retention guards pin the
    // allocations. The explicit download below synchronizes stream-managed
    // postprocessing and is the visible device-to-host boundary for the final
    // output.
    let host_spectrum = download_tensor(engine.runtime(), &spectrum)?;
    assert_eq!(host_spectrum.dtype(), DType::C32);
    assert_eq!(host_spectrum.shape(), &[3]);
    let values = host_spectrum.as_slice::<Complex32>()?;
    let expected = [
        Complex32::new(10.0, 0.0),
        Complex32::new(-2.0, 2.0),
        Complex32::new(-2.0, 0.0),
    ];
    assert_eq!(values.len(), expected.len());
    for (index, (actual, expected)) in values.iter().zip(expected).enumerate() {
        assert!(
            (*actual - expected).norm() <= 1.0e-5,
            "rfft value {index} differs: actual {actual:?}, expected {expected:?}"
        );
    }

    Ok(())
}
```
<!-- end-snippet-source -->

In ordinary docs CI, the CUDA feature is compile-checked and the tutorial
runner may also run this binary without a CUDA device. In that case the binary
prints a `TENFERRO_TUTORIAL_SKIP:` diagnostic and the runner reports the
hardware-dependent tutorial as skipped; it does not claim that the CUDA
assertions ran. The same explicit skip is used if device enumeration is empty,
even if the availability probe was positive. A compile-only `--no-run` check
never attempts CUDA execution.

To require the assertions to execute, set `TENFERRO_REQUIRE_CUDA=1`. With this
strict mode, unavailable CUDA, device-enumeration errors, or an empty device
list return failure instead of a skip. A successful command therefore proves
that this tutorial reached and completed its CUDA assertions. For example, on
an A100 or another configured CUDA host:

```bash
TENFERRO_REQUIRE_CUDA=1 \
CUDA_PATH=/usr/local/cuda \
LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} \
cargo run -p tenferro-tutorial-code --no-default-features \
  --features cuda,doc-snippets --bin cuda_fft
```

CUDA supports one-dimensional transforms with these dtype combinations:

| Operation | CUDA input → output |
| --- | --- |
| `fft` | `C32 → C32`, `C64 → C64`, `F32 → C32` (full Hermitian), `F64 → C64` (full Hermitian) |
| `ifft` | `C32 → C32`, `C64 → C64` |
| `rfft` | `F32 → C32`, `F64 → C64` (one-sided) |
| `irfft` | `C32 → F32`, `C64 → F64` |

The input must already be resident on the exact `CudaRuntime` borrowed by the
execution session. CUDA FFT does not implicitly transfer a host or foreign-
runtime tensor and never falls back to CPU RustFFT; upload and download are
caller-visible operations. `n` truncates or zero-pads C2C/R2C input on device,
with padding allocated and filled as semantic device zeros; C2R uses `n` only
for the real output length and consumes its validated half-spectrum unchanged.
Normalization is applied on device using the same `FftNorm` rules described
above. cuFFT execution enters the credentialed raw session: a fresh session-scoped
work area is allocated, the input/output allocations are retained, the vendor
call is enqueued, and the bound stream is synchronized before the session
returns, so the session's tensor spans and work area cannot be reclaimed while
vendor work is still using them. A failed synchronization intentionally
forgets the work area and the input/output retention guards (issue #967
invariant). Subsequent CUDA normalization, Hermitian completion, and axis
restoration remain stream-managed; an explicit download synchronizes the final
output. Cache eviction or clear retires plans under a context-restoring guard
rather than dropping them while queued work may still be active. cuFFT/provider
failures are returned as typed errors rather than producing a host result.

### Concrete Tensor And TensorRead

Use `FftOps` for immediate non-AD execution on an explicit backend. The same
methods accept an owned `Tensor`, a borrowed `TensorRead` view (transposed,
sliced, or negative-stride), and typed `TypedTensor<T>` / `TypedTensorView<T>`
values. On the CPU provider a compact column-major operand is read in place and
any other view is gathered once into a compact buffer on the same device.

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#tenferro_fft_22 -->
```rust
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::FftOps;
use tenferro_tensor::{Tensor, TensorRead, TensorView, TypedTensorView};

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let full = x.fft(&mut engine)?;
let one_sided = x.rfft(&mut engine)?;
assert_eq!(full.as_slice::<Complex64>()?[0], Complex64::new(10.0, 0.0));
assert_eq!(one_sided.shape(), &[3]);

let data = [1.0_f64, 99.0, 2.0, 99.0, 3.0, 99.0, 4.0];
let view = TypedTensorView::from_slice([4], [2], 0, &data)?;
let read = TensorRead::from_view(TensorView::F64(view));
let read_full = read.fft(&mut engine)?;
assert_eq!(
    read_full.as_slice::<Complex64>()?[0],
    Complex64::new(10.0, 0.0),
);
```
<!-- end-snippet-source -->

Typed inputs return typed results whose scalar type follows the transform:
`fft` and `rfft` return the complex type of the input, and `irfft` of a
`TypedTensor<Complex64>` returns a `TypedTensor<f64>`.

### Eager Tensors

Use `EagerFftOps` inside `EagerRuntime::with_eager_session` for
immediate execution. The session methods (`sess.fft(&x)`,
`sess.fft_with(&x, &opts)`, and the other seven transforms) register the FFT
execution runtime on demand and record the existing extension
operation when gradients are enabled.
These methods do not modify their input.

### CPU output reuse and consuming FFT

Ordinary CPU host FFT results use the backend's existing buffer pool. Dropping
the final storage owner returns the allocation to its original pool, subject to
that pool's retention limit. A live result, alias, or retained AD value prevents
premature reuse. If the pool has already been destroyed, the allocation is freed
normally. This avoids repeated payload allocation; small metadata allocations
can still occur.

With `autodiff`, `sess.fft_in_place(x, &opts)` and `sess.ifft_in_place(x, &opts)`
consume an eager, compact column-major CPU host `C32` or `C64` tensor and transform its
existing allocation. Noncontiguous views are rejected unchanged; use the
borrowed FFT methods for those layouts.
They preserve shape and do not accept a requested transform length: an
`FftOptions` with `n: Some(..)` is rejected. Real
transforms, device/managed storage, active capture, and gradient-tracked inputs
are not supported by this consuming contract. `no_grad` does not make a tracked
input eligible. Exclusive ownership must be obtainable without an implicit
copy; release other owners or explicitly create an independent copy if needed.

`EagerFftInPlaceError::Rejected` returns the unchanged input in a `Box`, along
with its error source; `match` on the result before using `?` when you want
the input back, because `?` drops it. `Execution` reports failure after
ownership acquisition; the input is consumed and no rollback is promised. Keep
using the borrowed methods when the original value must remain available or
gradients are needed. The `EagerFftOps::fft_in_place` rustdoc includes
executable consuming-FFT examples.

### Traced Graphs

<!-- snippet-source: docs/tutorial-code/src/bin/math_snippets.rs#tenferro_fft_traced -->
```rust
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::TracedFftOps;
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};

fn cpu_runtime_with_fft(engine: &CpuEngine) -> Result<Runtime, Box<dyn std::error::Error>> {
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(engine)?)?;
    builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
        tenferro_cpu::runtime_engine_id()?,
    )?)?;
    Ok(builder.build()?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(
        vec![4],
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(3.0, 0.0),
            Complex64::new(4.0, 0.0),
        ],
    )
    .unwrap();
    let y = x.fft()?;

    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[])?;
    let mut engine = CpuEngine::serial();
    let runtime = cpu_runtime_with_fft(&engine)?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
    assert_eq!(outputs.len(), 1);
    let out = outputs.remove(0).into_tensor(&mut engine)?;
    assert_eq!(out.shape(), &[4]);
    assert_eq!(
        out.as_slice::<Complex64>().unwrap(),
        &[
            Complex64::new(10.0, 0.0),
            Complex64::new(-2.0, 2.0),
            Complex64::new(-2.0, 0.0),
            Complex64::new(-2.0, -2.0),
        ],
    );

    Ok(())
}
```
<!-- end-snippet-source -->

For real-input transforms, the transformed axis follows the standard
half-spectrum shape rule: input length `n` produces `n / 2 + 1` complex values
using integer division. When `irfft` receives `n = None`, it infers the output
length as `2 * (input_len - 1)`. That matches even-length round trips; for odd
original lengths it silently returns one element too short, so pass
`Some(original_len)`.

## Planned Extensions

The two-dimensional convenience wrappers are planned but not part of the
current API; use the `*n` transforms with two axes instead:

| Operation family | Purpose |
| --- | --- |
| `fft2`, `ifft2`, `rfft2`, `irfft2` | two-dimensional convenience wrappers |

## Compatibility Target

The compatibility target is the behavior users expect from:

- `torch.fft.fft`, `torch.fft.ifft`, `torch.fft.rfft`, `torch.fft.irfft`,
  and their `n`/`2` variants,
- `jax.numpy.fft.fft`, `jax.numpy.fft.ifft`, `jax.numpy.fft.rfft`,
  `jax.numpy.fft.irfft`, and their `n`/`2` variants.

The extension should normalize axes and lengths before execution, then
return results in the same logical axis order as the input. Backend-specific
layout or transposition needed to call an FFT implementation should stay inside
the extension.

## Automatic Differentiation

Every FFT is real-linear, so the registered extension rules give each
transform a JVP that applies the same transform to the tangent. VJPs apply the
adjoint under the cotangent convention of [Complex Autodiff](complex-ad.md)
(`<a, b> = Re(conj(a) * b)`), with the normalization swapped (`Backward` and
`Forward` exchange, `Ortho` stays):

- `fft` and `ifft` of a complex input: the opposite complex transform.
- `rfft`: the half-spectrum cotangent is zero-padded on the transform axis to
  the full length `n`, transformed back with the inverse complex transform,
  and its real part is the input cotangent. The bins `rfft` does not return
  carry no cotangent. `fft` of a real input is the same without the padding.
- `irfft`: the real cotangent goes through the one-sided forward transform,
  and every bin except DC and, for even `n`, Nyquist is doubled, because each
  such bin stands for itself and its conjugate mirror in the output. The
  imaginary parts of DC and Nyquist do not reach the output, so their
  cotangent is zero.
- `rfftn` and `irfftn` apply the same mapping on the last declared axis, the
  real one; the other axes use the complex rules.

A requested length `n` (or `shape`) that truncates or zero-pads the input is
undone on the cotangent, which is zero-padded or truncated back to the input
extent. The real-transform VJPs read the input extents, because the bin
weights depend on whether `n` is even; an input without concrete extents
reports an unsupported AD rule.

Use `AdContext` for explicit extension-rule ownership, or import
`tenferro_ad::TracedTensorAdExt` for the compact traced AD method syntax.
For eager AD, construct the runtime with `EagerRuntime::with_ad_context` using
the same `AdContext`.

## Status

`tenferro-fft` currently lives in the top-level `tenferro-fft` crate. It
supports `fft`, `ifft`, `rfft`, `irfft` and the multidimensional `fftn`,
`ifftn`, `rfftn`, `irfftn` through CPU RustFFT on host tensors and CUDA cuFFT
on exact CUDA residency. A multidimensional transform runs one one-axis
transform per axis, with the intermediate spectra kept on the device.

For the general extension mechanism, see
[Custom Tensor Operations](custom-operations.md).
