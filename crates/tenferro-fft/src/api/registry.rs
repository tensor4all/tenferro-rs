//! The FFT operation registry: one `api_ops!` invocation, the single source of
//! the public FFT grammar (`op`, `op_with` on three layers, plus the consuming
//! in-place transforms of exception E01).
//!
//! The macro generates the traits, the forwarding impls, the rustdoc and the
//! metadata constants; the bodies are `crate::api::{concrete, traced, eager}`.

use tenferro_runtime::extension::api_ops;

use crate::{DhtOptions, DhtnOptions, FftOptions, FftnOptions, R2rOptions, R2rnOptions};

api_ops! {
    family: fft;

    layer concrete {
        trait_doc: "FFTs on anything that implements `AsView`: owned and borrowed tensors, typed tensors and strided views. Results are `Tensor`s for erased inputs and typed tensors of the transform's dtype for typed inputs. Every operation takes the options last-but-one and the engine last.";
        trait_def: pub trait FftOps: tenferro_tensor::AsView;
        impl_def: impl<X: tenferro_tensor::AsView + ?Sized> FftOps for X;
        method_where: [Self::Repr: crate::FftRepr];
        receiver: self;
        tensor_arg: &impl tenferro_tensor::AsView<Repr = Self::Repr>;
        exec: &mut dyn tenferro_tensor::Engine;
        dest: tenferro_tensor::Dest<<<Output as tenferro_tensor::AsView>::Repr as tenferro_tensor::Repr>::Write<'_>>;
        result: tenferro_tensor::Result;
        types {
            C = <Self::Repr as crate::FftRepr>::Complex,
            R = <Self::Repr as crate::FftRepr>::Real,
            V = <Self::Repr as tenferro_tensor::Repr>::Value
        }
        forward: crate::api::concrete;
    }
    layer traced {
        trait_doc: "FFTs on traced tensors: each call records one FFT node and returns its traced result; execution happens when the graph is prepared and run.";
        trait_def: pub trait TracedFftOps;
        impl_def: impl TracedFftOps for tenferro_runtime::TracedTensor;
        method_where: [];
        receiver: self;
        tensor_arg: &tenferro_runtime::TracedTensor;
        result: tenferro_runtime::Result;
        types {
            C = tenferro_runtime::TracedTensor,
            R = tenferro_runtime::TracedTensor,
            V = tenferro_runtime::TracedTensor
        }
        forward: crate::api::traced;
    }
    layer eager {
        trait_doc: "FFTs on eager tensors, with the session as receiver. Eager operations execute immediately and record the tape for reverse-mode differentiation. The consuming in-place transforms `fft_in_place` and `ifft_in_place` (exception E01) live here too.";
        trait_def: pub trait EagerFftOps;
        impl_def: impl EagerFftOps for tenferro_ad::EagerSession<'_>;
        method_where: [];
        receiver: session;
        first_arg: &tenferro_ad::EagerTensor;
        tensor_arg: &tenferro_ad::EagerTensor;
        result: tenferro_ad::Result;
        types {
            C = tenferro_ad::EagerTensor,
            R = tenferro_ad::EagerTensor,
            V = tenferro_ad::EagerTensor
        }
        forward: crate::api::eager;
        cfg: feature = "autodiff";
        extra_decls {
            /// Consuming in-place forward FFT along `opts.axis` (exception E01).
            ///
            /// Consumes a uniquely owned, untracked, compact column-major CPU
            /// Complex32/Complex64 tensor and overwrites it with its FFT. Shape and
            /// allocation are preserved; no implicit copy occurs. A compact slice of
            /// a larger plain host allocation keeps that allocation: only the
            /// slice's logical elements are overwritten (#2023). A device-backed or
            /// managed owner must be whole-root. Gradient-tracked inputs and active
            /// trace capture are rejected even under `no_grad`. `opts.n` must be
            /// `None`: an in-place transform cannot change the length.
            ///
            /// # Errors
            ///
            /// [`EagerFftInPlaceError::Rejected`](crate::EagerFftInPlaceError::Rejected)
            /// returns the unchanged input with the reason (wrong dtype, layout,
            /// placement, `n` set, shared or tracked input).
            /// [`EagerFftInPlaceError::Execution`](crate::EagerFftInPlaceError::Execution)
            /// means the input was consumed. `?` converts the error to
            /// `tenferro_ad::Error` and drops a rejected input; `match` first to
            /// recover it.
            ///
            /// # Examples
            ///
            /// ```
            /// use num_complex::Complex64;
            /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
            /// use tenferro_cpu::CpuEngine;
            /// use tenferro_fft::{EagerFftInPlaceError, EagerFftOps, FftOptions};
            ///
            /// let runtime = EagerRuntime::new()?;
            /// let mut engine = CpuEngine::serial();
            /// let x = runtime.constant_from(Tensor::from_vec_col_major([2], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)])?)?;
            /// // Match before `?` to recover a rejected input.
            /// let x = match runtime.with_eager_session(&mut engine, |s| {
            ///     Ok::<_, tenferro_ad::Error>(s.fft_in_place(x, &FftOptions::default().n(Some(4))))
            /// })? {
            ///     Err(EagerFftInPlaceError::Rejected { input, .. }) => *input,
            ///     other => panic!("a length change must be rejected: {other:?}"),
            /// };
            /// let y = runtime.with_eager_session(&mut engine, |s| {
            ///     Ok::<_, tenferro_ad::Error>(s.fft_in_place(x, &FftOptions::default())?)
            /// })?;
            /// assert_eq!(y.value()?.as_slice::<Complex64>()?[0], Complex64::new(3.0, 0.0));
            /// # Ok::<(), Box<dyn std::error::Error>>(())
            /// ```
            fn fft_in_place(
                &mut self,
                x: tenferro_ad::EagerTensor,
                opts: &crate::FftOptions,
            ) -> ::std::result::Result<tenferro_ad::EagerTensor, crate::EagerFftInPlaceError>;

            /// Consuming in-place inverse FFT along `opts.axis` (exception E01).
            ///
            /// Same contract as [`fft_in_place`](Self::fft_in_place).
            ///
            /// # Errors
            ///
            /// As [`fft_in_place`](Self::fft_in_place).
            ///
            /// # Examples
            ///
            /// ```
            /// use num_complex::Complex64;
            /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
            /// use tenferro_cpu::CpuEngine;
            /// use tenferro_fft::{EagerFftOps, FftOptions};
            ///
            /// let runtime = EagerRuntime::new()?;
            /// let x = runtime.constant_from(Tensor::from_vec_col_major([2], vec![Complex64::new(3.0, 0.0), Complex64::new(-1.0, 0.0)])?)?;
            /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
            ///     Ok::<_, tenferro_ad::Error>(s.ifft_in_place(x, &FftOptions::default())?)
            /// })?;
            /// assert_eq!(y.value()?.as_slice::<Complex64>()?[1], Complex64::new(2.0, 0.0));
            /// # Ok::<(), Box<dyn std::error::Error>>(())
            /// ```
            fn ifft_in_place(
                &mut self,
                x: tenferro_ad::EagerTensor,
                opts: &crate::FftOptions,
            ) -> ::std::result::Result<tenferro_ad::EagerTensor, crate::EagerFftInPlaceError>;
        }
        extra_impls {
            fn fft_in_place(
                &mut self,
                x: tenferro_ad::EagerTensor,
                opts: &crate::FftOptions,
            ) -> ::std::result::Result<tenferro_ad::EagerTensor, crate::EagerFftInPlaceError> {
                crate::api::eager::in_place(self, "fft_in_place", x, crate::FftOperation::C2cForward, opts)
            }

            fn ifft_in_place(
                &mut self,
                x: tenferro_ad::EagerTensor,
                opts: &crate::FftOptions,
            ) -> ::std::result::Result<tenferro_ad::EagerTensor, crate::EagerFftInPlaceError> {
                crate::api::eager::in_place(self, "ifft_in_place", x, crate::FftOperation::C2cInverse, opts)
            }
        }
    }

    op fft {
        summary: "One-axis discrete Fourier transform along `axis` (default the last axis).";
        operands: (a);
        options: FftOptions;
        output: C;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result is complex (Complex32 for f32/Complex32 inputs, Complex64 otherwise); a real input is transformed as a complex one with zero imaginary part.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?;
let y = x.fft(&mut engine)?;
let z = x.fft_with(&FftOptions::default().axis(0), &mut engine)?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);

let mut out = z.duplicate()?;
x.fft_into(&FftOptions::default().axis(0), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?;
let y = x.fft()?;
let z = x.fft_with(&FftOptions::default().axis(0))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?)?;
    let y = s.fft(&x)?;
    let z = s.fft_with(&x, &FftOptions::default().axis(0))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.value()?.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op ifft {
        summary: "One-axis inverse discrete Fourier transform along `axis`.";
        operands: (a);
        options: FftOptions;
        output: C;
        dtypes: "`a`: Complex32 or Complex64. The result has the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![4], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)])?;
let y = x.ifft(&mut engine)?;
let z = x.ifft_with(&FftOptions::default().axis(0), &mut engine)?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(2.5, 0.0)).norm() < 1e-12);

let mut out = z.duplicate()?;
x.ifft_into(&FftOptions::default().axis(0), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![4], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)])?;
let y = x.ifft()?;
let z = x.ifft_with(&FftOptions::default().axis(0))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(2.5, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![4], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)])?)?;
    let y = s.ifft(&x)?;
    let z = s.ifft_with(&x, &FftOptions::default().axis(0))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.value()?.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(2.5, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op rfft {
        summary: "One-axis transform of a real signal, returning the one-sided spectrum.";
        operands: (a);
        options: FftOptions;
        output: C;
        dtypes: "`a`: f32 or f64. The result is the one-sided complex spectrum (Complex32 or Complex64) of length `n / 2 + 1` along `axis`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?;
let y = x.rfft(&mut engine)?;
let z = x.rfft_with(&FftOptions::default().axis(0), &mut engine)?;
assert_eq!(y.shape(), &[3]);
assert_eq!(z.shape(), &[3]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);

let mut out = z.duplicate()?;
x.rfft_into(&FftOptions::default().axis(0), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?;
let y = x.rfft()?;
let z = x.rfft_with(&FftOptions::default().axis(0))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[3]);
assert_eq!(z.shape(), &[3]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?)?;
    let y = s.rfft(&x)?;
    let z = s.rfft_with(&x, &FftOptions::default().axis(0))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[3]);
assert_eq!(z.shape(), &[3]);
let v = y.value()?.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op irfft {
        summary: "Inverse of `rfft`: a one-sided spectrum back to a real signal.";
        operands: (a);
        options: FftOptions;
        output: R;
        dtypes: "`a`: Complex32 or Complex64 (a one-sided spectrum). The result is real (f32 or f64); its length along `axis` is `n`, by default `2 * (m - 1)`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![3], vec![Complex64::new(10.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(-2.0, 0.0)])?;
let y = x.irfft(&mut engine)?;
let z = x.irfft_with(&FftOptions::default().n(Some(4)), &mut engine)?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.as_slice::<f64>()?[0];
assert!((v - 2.0).abs() < 1e-12);

let mut out = z.duplicate()?;
x.irfft_into(&FftOptions::default().n(Some(4)), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![3], vec![Complex64::new(10.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(-2.0, 0.0)])?;
let y = x.irfft()?;
let z = x.irfft_with(&FftOptions::default().n(Some(4)))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.as_slice::<f64>()?[0];
assert!((v - 2.0).abs() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![3], vec![Complex64::new(10.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(-2.0, 0.0)])?)?;
    let y = s.irfft(&x)?;
    let z = s.irfft_with(&x, &FftOptions::default().n(Some(4)))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[4]);
assert_eq!(z.shape(), &[4]);
let v = y.value()?.as_slice::<f64>()?[0];
assert!((v - 2.0).abs() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op fftn {
        summary: "N-dimensional discrete Fourier transform over `axes` (default every axis).";
        operands: (a);
        options: FftnOptions;
        output: C;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result is complex, as for `fft`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftnOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?;
let y = x.fftn(&mut engine)?;
let z = x.fftn_with(&FftnOptions::default().axes(vec![0, 1]), &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.shape(), &[2, 2]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);

let mut out = z.duplicate()?;
x.fftn_into(&FftnOptions::default().axes(vec![0, 1]), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftnOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?;
let y = x.fftn()?;
let z = x.fftn_with(&FftnOptions::default().axes(vec![0, 1]))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.shape(), &[2, 2]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftnOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64])?)?;
    let y = s.fftn(&x)?;
    let z = s.fftn_with(&x, &FftnOptions::default().axes(vec![0, 1]))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.shape(), &[2, 2]);
let v = y.value()?.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(10.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op ifftn {
        summary: "N-dimensional inverse discrete Fourier transform over `axes`.";
        operands: (a);
        options: FftnOptions;
        output: C;
        dtypes: "`a`: Complex32 or Complex64. The result has the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftnOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)])?;
let y = x.ifftn(&mut engine)?;
let z = x.ifftn_with(&FftnOptions::default().axes(vec![0, 1]), &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.shape(), &[2, 2]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(2.5, 0.0)).norm() < 1e-12);

let mut out = z.duplicate()?;
x.ifftn_into(&FftnOptions::default().axes(vec![0, 1]), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftnOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2, 2], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)])?;
let y = x.ifftn()?;
let z = x.ifftn_with(&FftnOptions::default().axes(vec![0, 1]))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.shape(), &[2, 2]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(2.5, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftnOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)])?)?;
    let y = s.ifftn(&x)?;
    let z = s.ifftn_with(&x, &FftnOptions::default().axes(vec![0, 1]))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.shape(), &[2, 2]);
let v = y.value()?.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(2.5, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op rfftn {
        summary: "N-dimensional transform of a real signal; the last transformed axis is one-sided.";
        operands: (a);
        options: FftnOptions;
        output: C;
        dtypes: "`a`: f32 or f64. The result is complex; the last transformed axis is one-sided (`n / 2 + 1`).";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftnOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2, 4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64, 5.0_f64, 6.0_f64, 7.0_f64, 8.0_f64])?;
let y = x.rfftn(&mut engine)?;
let z = x.rfftn_with(&FftnOptions::default().axes(vec![0, 1]), &mut engine)?;
assert_eq!(y.shape(), &[2, 3]);
assert_eq!(z.shape(), &[2, 3]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(36.0, 0.0)).norm() < 1e-12);

let mut out = z.duplicate()?;
x.rfftn_into(&FftnOptions::default().axes(vec![0, 1]), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftnOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2, 4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64, 5.0_f64, 6.0_f64, 7.0_f64, 8.0_f64])?;
let y = x.rfftn()?;
let z = x.rfftn_with(&FftnOptions::default().axes(vec![0, 1]))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[2, 3]);
assert_eq!(z.shape(), &[2, 3]);
let v = y.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(36.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftnOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2, 4], vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64, 5.0_f64, 6.0_f64, 7.0_f64, 8.0_f64])?)?;
    let y = s.rfftn(&x)?;
    let z = s.rfftn_with(&x, &FftnOptions::default().axes(vec![0, 1]))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[2, 3]);
assert_eq!(z.shape(), &[2, 3]);
let v = y.value()?.as_slice::<Complex64>()?[0];
assert!((v - Complex64::new(36.0, 0.0)).norm() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op irfftn {
        summary: "Inverse of `rfftn`.";
        operands: (a);
        options: FftnOptions;
        output: R;
        dtypes: "`a`: Complex32 or Complex64. The result is real (f32 or f64); the last transformed axis has length `2 * (m - 1)` unless `shape` says otherwise.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`"];
        example concrete: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, FftnOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2, 3], vec![Complex64::new(8.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)])?;
let y = x.irfftn(&mut engine)?;
let z = x.irfftn_with(&FftnOptions::default().shape(Some(vec![2, 4])), &mut engine)?;
assert_eq!(y.shape(), &[2, 4]);
assert_eq!(z.shape(), &[2, 4]);
let v = y.as_slice::<f64>()?[0];
assert!((v - 1.0).abs() < 1e-12);

let mut out = z.duplicate()?;
x.irfftn_into(&FftnOptions::default().shape(Some(vec![2, 4])), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.shape(), z.shape());
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{TracedFftOps, FftnOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2, 3], vec![Complex64::new(8.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)])?;
let y = x.irfftn()?;
let z = x.irfftn_with(&FftnOptions::default().shape(Some(vec![2, 4])))?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[2, 4]);
assert_eq!(z.shape(), &[2, 4]);
let v = y.as_slice::<f64>()?[0];
assert!((v - 1.0).abs() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use num_complex::Complex64;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, FftnOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2, 3], vec![Complex64::new(8.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)])?)?;
    let y = s.irfftn(&x)?;
    let z = s.irfftn_with(&x, &FftnOptions::default().shape(Some(vec![2, 4])))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[2, 4]);
assert_eq!(z.shape(), &[2, 4]);
let v = y.value()?.as_slice::<f64>()?[0];
assert!((v - 1.0).abs() < 1e-12);
# let _ = Complex64::new(0.0, 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op r2r {
        summary: "One-axis real-to-real discrete cosine or sine transform (DCT/DST I-IV) along `axis`.";
        operands: (a);
        options: R2rOptions;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans and scratch fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. Operands stay on their device; nothing is transferred.";
        errors: [Validation, Unsupported];
        omissions: [
            "lanes (`CpuEngine::with_lanes`): an R2R transform on a lane engine returns `Unsupported`",
            "CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, R2rKind, R2rOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0_f64])?;
let y = x.r2r(&mut engine)?;
let z = x.r2r_with(&R2rOptions::default().kind(R2rKind::DctI), &mut engine)?;
assert_eq!(y.shape(), &[2]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, -2.0]);

let mut out = z.duplicate()?;
x.r2r_into(&R2rOptions::default().kind(R2rKind::DctI), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, &[4.0, -2.0]);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{R2rKind, R2rOptions, TracedFftOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 3.0_f64])?;
let y = x.r2r()?;
let z = x.r2r_with(&R2rOptions::default().kind(R2rKind::DctI))?;

let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[2]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, -2.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, R2rKind, R2rOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0_f64])?)?;
    let y = s.r2r(&x)?;
    let z = s.r2r_with(&x, &R2rOptions::default().kind(R2rKind::DctI))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[2]);
assert_eq!(z.value()?.as_slice::<f64>()?, &[4.0, -2.0]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op r2rn {
        summary: "N-dimensional separable real-to-real transform (DCT/DST I-IV) over `axes`.";
        operands: (a);
        options: R2rnOptions;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans, scratch and multi-axis intermediates fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. The transform runs one one-axis R2R transform per axis with per-axis scaling.";
        errors: [Validation, Unsupported];
        omissions: [
            "lanes (`CpuEngine::with_lanes`): an R2R transform on a lane engine returns `Unsupported`",
            "CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftOps, R2rKind, R2rnOptions};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
let y = x.r2rn(&mut engine)?;
let z = x.r2rn_with(&R2rnOptions::default().kinds(vec![R2rKind::DctI]), &mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);

let mut out = z.duplicate()?;
x.r2rn_into(&R2rnOptions::default().kinds(vec![R2rKind::DctI]), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{R2rKind, R2rnOptions, TracedFftOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
let y = x.r2rn()?;
let z = x.r2rn_with(&R2rnOptions::default().kinds(vec![R2rKind::DctI]))?;

let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{EagerFftOps, R2rKind, R2rnOptions};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?)?;
    let y = s.r2rn(&x)?;
    let z = s.r2rn_with(&x, &R2rnOptions::default().kinds(vec![R2rKind::DctI]))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(z.value()?.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op dht {
        summary: "One-axis discrete Hartley transform (FFTW `DHT`) along `axis`.";
        operands: (a);
        options: DhtOptions;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans and scratch fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. Operands stay on their device; nothing is transferred.";
        errors: [Validation, Unsupported];
        omissions: [
            "lanes (`CpuEngine::with_lanes`): a DHT on a lane engine returns `Unsupported`",
            "CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, FftOps};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0_f64])?;
let y = x.dht(&mut engine)?;
let z = x.dht_with(&DhtOptions::default().axis(0), &mut engine)?;
assert_eq!(y.as_slice::<f64>()?, &[4.0, -2.0]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, -2.0]);

let mut out = z.duplicate()?;
x.dht_into(&DhtOptions::default().axis(0), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, &[4.0, -2.0]);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, TracedFftOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 3.0_f64])?;
let y = x.dht()?;
let z = x.dht_with(&DhtOptions::default().axis(0))?;

let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.as_slice::<f64>()?, &[4.0, -2.0]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, -2.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, EagerFftOps};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0_f64])?)?;
    let y = s.dht(&x)?;
    let z = s.dht_with(&x, &DhtOptions::default().axis(0))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.value()?.as_slice::<f64>()?, &[4.0, -2.0]);
assert_eq!(z.value()?.as_slice::<f64>()?, &[4.0, -2.0]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op dhtn {
        summary: "N-dimensional separable discrete Hartley transform (product of 1D DHTs) over `axes`.";
        operands: (a);
        options: DhtnOptions;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        layout: "On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans, scratch and multi-axis intermediates fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. The transform is the separable product of 1D DHTs along each resolved axis.";
        errors: [Validation, Unsupported];
        omissions: [
            "lanes (`CpuEngine::with_lanes`): a DHT on a lane engine returns `Unsupported`",
            "CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)"
        ];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtnOptions, FftOps};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let x = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
let y = x.dhtn(&mut engine)?;
let z = x.dhtn_with(&DhtnOptions::default().axes(vec![0, 1]), &mut engine)?;
assert_eq!(y.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);

let mut out = z.duplicate()?;
x.dhtn_into(&DhtnOptions::default().axes(vec![0, 1]), &mut engine, tenferro_tensor::Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtnOptions, TracedFftOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
let y = x.dhtn()?;
let z = x.dhtn_with(&DhtnOptions::default().axes(vec![0, 1]))?;

let program = GraphCompiler::new().compile(&[&y, &z], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let y = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let z = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(y.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
assert_eq!(z.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtnOptions, EagerFftOps};
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let (y, z) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let x = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?)?;
    let y = s.dhtn(&x)?;
    let z = s.dhtn_with(&x, &DhtnOptions::default().axes(vec![0, 1]))?;
    Ok::<_, tenferro_ad::Error>((y, z))
})?;
assert_eq!(y.value()?.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
assert_eq!(z.value()?.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    exceptions {
        E01 {
            symbols: [
                "tenferro_fft::EagerFftOps::fft_in_place",
                "tenferro_fft::EagerFftOps::ifft_in_place",
                "tenferro_fft::EagerFftInPlaceError"
            ];
            scope: "consuming eager FFTs that reuse the input storage";
            category: "in-place | consuming";
            owner_module: "tenferro_fft::eager_in_place";
            reason: "an FFT of a large compact complex tensor can reuse its storage; the grammar's `_into` writes to a separate destination and cannot express a consumed input";
            verification: "src/api/tests/registry.rs: a length change and a real input are Rejected with the input returned unchanged; an accepted call equals the out-of-place fft bit for bit";
            exit_condition: "a consuming `Dest` form in the grammar";
            status: retained;
        }
        E02 {
            symbols: [
                "tenferro_fft::FftExecutor::fft_with",
                "tenferro_fft::FftExecutor::fft_into",
                "tenferro_fft::FftExecutor::ifft_with",
                "tenferro_fft::FftExecutor::ifft_into",
                "tenferro_fft::FftExecutor::rfft_with",
                "tenferro_fft::FftExecutor::rfft_into",
                "tenferro_fft::FftExecutor::irfft_with",
                "tenferro_fft::FftExecutor::irfft_into",
                "tenferro_fft::FftExecutor::fftn_with",
                "tenferro_fft::FftExecutor::fftn_into",
                "tenferro_fft::FftExecutor::ifftn_with",
                "tenferro_fft::FftExecutor::ifftn_into",
                "tenferro_fft::FftExecutor::rfftn_with",
                "tenferro_fft::FftExecutor::rfftn_into",
                "tenferro_fft::FftExecutor::irfftn_with",
                "tenferro_fft::FftExecutor::irfftn_into",
                "tenferro_fft::FftExecutor::r2r_with",
                "tenferro_fft::FftExecutor::r2r_into",
                "tenferro_fft::FftExecutor::r2rn_with",
                "tenferro_fft::FftExecutor::r2rn_into",
                "tenferro_fft::FftExecutor::dht_with",
                "tenferro_fft::FftExecutor::dht_into",
                "tenferro_fft::FftExecutor::dhtn_with",
                "tenferro_fft::FftExecutor::dhtn_into",
                "tenferro_fft::FftExecutor::new",
                "tenferro_fft::FftExecutor::plan_cache",
                "tenferro_fft::FftExecutor::plan_cache_mut",
                "tenferro_fft::FftExecutor::cache_stats",
                "tenferro_fft::FftExecutor::clear_cache"
            ];
            scope: "the caller-owned FFT plan cache and its transforms";
            category: "cache owner";
            owner_module: "tenferro_fft";
            reason: "the receiver is the plan cache, not the input; the transforms take the input, the options and the engine in grammar order";
            verification: "src/api/tests/registry.rs: every `_with` equals the `FftOps` result bit for bit and fills the caller's plan cache, and every `AsView` input form gives the owned input's shape, dtype and bits while reusing its warmed plans";
            exit_condition: "plan caches owned by the engine for every caller";
            status: retained;
        }
        E20 {
            symbols: [
                "tenferro_fft::R2rKind::inverse_kind",
                "tenferro_fft::R2rKind::checked_logical_dft_len",
                "tenferro_fft::R2rOptions::kind",
                "tenferro_fft::R2rOptions::n",
                "tenferro_fft::R2rOptions::axis",
                "tenferro_fft::R2rOptions::norm",
                "tenferro_fft::R2rnOptions::shape",
                "tenferro_fft::R2rnOptions::axes",
                "tenferro_fft::R2rnOptions::norm",
                "tenferro_fft::DhtOptions::n",
                "tenferro_fft::DhtOptions::axis",
                "tenferro_fft::DhtOptions::norm",
                "tenferro_fft::DhtnOptions::shape",
                "tenferro_fft::DhtnOptions::axes",
                "tenferro_fft::DhtnOptions::norm"
            ];
            scope: "R2R/DHT options builders and R2rKind helpers";
            category: "options and spec helpers";
            owner_module: "tenferro_fft::options, tenferro_fft::spec";
            reason: "inherent builder setters on #[non_exhaustive] R2R/DHT options structs and R2rKind mathematical helpers (#2651, #3017)";
            verification: "doctests on R2rKind, R2rOptions, R2rnOptions, DhtOptions, DhtnOptions and tests/r2r_dht.rs";
            exit_condition: "none; permanent options and spec surface";
            status: retained;
        }
        E21 {
            symbols: [
                "tenferro_fft::R2rnOptions::kinds"
            ];
            scope: "per-axis R2rKind list setter on R2rnOptions";
            category: "options builder";
            owner_module: "tenferro_fft::options";
            reason: "sets the per-axis Vec<R2rKind> on N-dimensional R2rnOptions, distinct from single-axis R2rOptions::kind (#2651, #3017)";
            verification: "doctest on R2rnOptions::kinds and tests/r2r_dht.rs";
            exit_condition: "none; permanent options surface";
            distinct_from: "kind";
            status: retained;
        }
        E22 {
            symbols: [
                "tenferro_fft::FftPlanSpec::r2r_norm"
            ];
            scope: "R2R/DHT normalization accessor on FftPlanSpec";
            category: "spec accessor";
            owner_module: "tenferro_fft::spec";
            reason: "returns the Option<R2rNorm> normalization convention on FftPlanSpec for R2R/DHT plans, unrelated to neural-network rms_norm (#2651, #3017)";
            verification: "doctest on FftPlanSpec::r2r_norm and tests/r2r_dht.rs";
            exit_condition: "none; permanent spec surface";
            distinct_from: "rms_norm";
            status: retained;
        }
        E23 {
            symbols: [
                "tenferro_fft::FftExecutor::fftn_in_place",
                "tenferro_fft::FftExecutor::ifftn_in_place",
                "tenferro_fft::FftExecutor::fft_in_place",
                "tenferro_fft::FftExecutor::ifft_in_place",
                "tenferro_fft::FftExecutor::r2r_in_place",
                "tenferro_fft::FftExecutor::dht_in_place"
            ];
            scope: "C2C FFTs, R2R (DCT/DST I-IV) and DHT transforms that overwrite a caller's borrowed CPU buffer, axis by axis (#2985, #3100); the C2C ones also overwrite a borrowed CUDA buffer (#3025)";
            category: "in-place | cache owner";
            owner_module: "tenferro_fft::executor_in_place";
            distinct_from: "fft_in_place";
            reason: "not the consuming eager E01 `fft_in_place`: these borrow a `TensorWrite` (owned tensor or a compact view at an offset), need no autodiff, accept `n`/`shape` equal to the extents, and transform in place without caller-side staging or `_into` intermediates";
            verification: "tests/fft_in_place.rs: pinned numpy.fft values and direct R2R/DHT formulas, parity with `_into` on serial and parallel grids (leading and strided axes, real and complex, length-1 and empty batches), view offset spans, validation before any write; tests/in_place_allocations.rs: no whole-batch staging cold, zero allocations warmed (including length-1 FFTW DCT-II); tests/fftw.rs: native FFTW execution and parity; tests/cuda_fft/in_place.rs: CUDA parity with the CPU result and `_into`, view spans, refusals, plan separation, no grid-sized reservation";
            exit_condition: "a borrowed in-place `Dest` form in the grammar";
            status: retained;
        }
        E24 {
            symbols: [
                "tenferro_fft::Fftw::installed",
                "tenferro_fft::Fftw::planning",
                "tenferro_fft::Fftw::threads"
            ];
            scope: "FFTW provider and its configured settings (#3043)";
            category: "provider metadata";
            owner_module: "tenferro_fft::fftw";
            distinct_from: "install";
            reason: "`installed` reads the current provider without installing one; its getters return configuration, not tensor operations";
            verification: "tests/fftw.rs: installed_reports_the_current_provider_settings";
            exit_condition: "none; provider metadata is outside the operation grammar";
            status: retained;
        }
    }
}
