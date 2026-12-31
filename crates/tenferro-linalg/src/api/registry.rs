//! The linalg operation registry: one `api_ops!` invocation, the single source
//! of the public linalg grammar (`op`, `op_with`, `op_into` on three layers).
//!
//! The macro generates the traits, the forwarding impls, the rustdoc and the
//! metadata constants; the numerical bodies are the hand-written functions of
//! `crate::api::{concrete, traced, eager}`.

#![allow(clippy::type_complexity)]

use tenferro_runtime::extension::api_ops;

use crate::{
    CholeskyOptions, Eig, Eigh, EighOptions, EigvalshOptions, FullPivLu, FullPivLuTruncated,
    FullPivLuTruncation, HouseholderQr, Lu, NormOptions, PinvOptions, Qr, QrOptions,
    RankRevealingQrOptions, RankRevealingQrResult, Slogdet, Svd, SvdOptions, SvdvalsOptions,
    TriangularSolveOptions,
};

api_ops! {
    family: linalg;
    destination_policy;

    layer concrete {
        trait_doc: "Linear algebra on anything that implements `AsView`: owned and borrowed tensors, typed tensors and strided views. Results are `Tensor`s for erased inputs and typed tensors for typed inputs. Every operation takes the options last-but-one and the engine last.";
        trait_def: pub trait LinalgOps: tenferro_tensor::AsView;
        impl_def: impl<X: tenferro_tensor::AsView + ?Sized> LinalgOps for X;
        method_where: [Self::Repr: crate::LinalgRepr];
        receiver: self;
        tensor_arg: &impl tenferro_tensor::AsView<Repr = Self::Repr>;
        exec: &mut dyn tenferro_tensor::Engine;
        dest: tenferro_tensor::Dest<<Self::Repr as tenferro_tensor::Repr>::Write<'_>>;
        result: tenferro_tensor::Result;
        types {
            V = <Self::Repr as tenferro_tensor::Repr>::Value,
            R = <Self::Repr as crate::LinalgRepr>::Real,
            C = <Self::Repr as crate::LinalgRepr>::Complex,
            I = <Self::Repr as crate::LinalgRepr>::Index,
            WV = tenferro_tensor::Dest<<Self::Repr as tenferro_tensor::Repr>::Write<'_>>,
            WR = tenferro_tensor::Dest<<Self::Repr as crate::LinalgRepr>::RealWrite<'_>>,
            WC = tenferro_tensor::Dest<<<Self::Repr as crate::LinalgRepr>::ComplexRepr as tenferro_tensor::Repr>::Write<'_>>,
            WI = tenferro_tensor::Dest<<<Self::Repr as crate::LinalgRepr>::IndexRepr as tenferro_tensor::Repr>::Write<'_>>
        }
        forward: crate::api::concrete;
        extra_decls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token);
        }
        extra_impls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token) {}
        }
    }
    layer traced {
        trait_doc: r#"Linear algebra on traced tensors: each call records graph nodes and returns traced results; execution happens when the graph is prepared and run. Shape and dtype problems that are known at record time are reported by the call; the rest surface when the graph is compiled or run.

The trait is sealed: an implementation outside `tenferro-linalg` is rejected even when every ordinary method is provided.

```compile_fail
use tenferro_linalg::*;

struct Outside;

impl TracedLinalgOps for Outside {
    // Every ordinary method is implemented; the sealed one cannot be.
#    fn svd(&self) -> tenferro_runtime::Result<Svd<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn svd_with(&self, options: &SvdOptions) -> tenferro_runtime::Result<Svd<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn svdvals(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn svdvals_with(&self, options: &SvdvalsOptions) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn qr(&self) -> tenferro_runtime::Result<Qr<tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn qr_with(&self, options: &QrOptions) -> tenferro_runtime::Result<Qr<tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn householder_qr(&self) -> tenferro_runtime::Result<HouseholderQr<tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn rank_revealing_qr(&self) -> tenferro_runtime::Result<RankRevealingQrResult<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn rank_revealing_qr_with(&self, options: &RankRevealingQrOptions) -> tenferro_runtime::Result<RankRevealingQrResult<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn lu(&self) -> tenferro_runtime::Result<Lu<tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn full_piv_lu(&self) -> tenferro_runtime::Result<FullPivLu<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn full_piv_lu_solve(&self, b: &tenferro_runtime::TracedTensor) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn solve(&self, b: &tenferro_runtime::TracedTensor) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn lstsq(&self, b: &tenferro_runtime::TracedTensor) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn triangular_solve(&self, b: &tenferro_runtime::TracedTensor) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn triangular_solve_with(&self, b: &tenferro_runtime::TracedTensor, options: &TriangularSolveOptions) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn cholesky(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn cholesky_with(&self, options: &CholeskyOptions) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn eig(&self) -> tenferro_runtime::Result<Eig<tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn eigvals(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn eigh(&self) -> tenferro_runtime::Result<Eigh<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn eigh_with(&self, options: &EighOptions) -> tenferro_runtime::Result<Eigh<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn eigvalsh(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn eigvalsh_with(&self, options: &EigvalshOptions) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn slogdet(&self) -> tenferro_runtime::Result<Slogdet<tenferro_runtime::TracedTensor, tenferro_runtime::TracedTensor>> { unimplemented!() }
#    fn det(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn inv(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn pinv(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn pinv_with(&self, options: &PinvOptions) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn norm(&self) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn norm_with(&self, options: &NormOptions) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
#    fn outer(&self, b: &tenferro_runtime::TracedTensor) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> { unimplemented!() }
}
```"#;
        trait_def: pub trait TracedLinalgOps;
        impl_def: impl TracedLinalgOps for tenferro_runtime::TracedTensor;
        method_where: [];
        receiver: self;
        tensor_arg: &tenferro_runtime::TracedTensor;
        result: tenferro_runtime::Result;
        types {
            V = tenferro_runtime::TracedTensor,
            R = tenferro_runtime::TracedTensor,
            C = tenferro_runtime::TracedTensor,
            I = tenferro_runtime::TracedTensor
        }
        forward: crate::api::traced;
        extra_decls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token);
        }
        extra_impls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token) {}
        }
    }
    layer eager {
        trait_doc: "Linear algebra on eager tensors, with the session as receiver. Eager operations execute immediately and record the tape for reverse-mode differentiation.";
        trait_def: pub trait EagerLinalgOps;
        impl_def: impl EagerLinalgOps for tenferro_ad::EagerSession<'_>;
        method_where: [];
        receiver: session;
        first_arg: &tenferro_ad::EagerTensor;
        tensor_arg: &tenferro_ad::EagerTensor;
        result: tenferro_ad::Result;
        types {
            V = tenferro_ad::EagerTensor,
            R = tenferro_ad::EagerTensor,
            C = tenferro_ad::EagerTensor,
            I = tenferro_ad::EagerTensor
        }
        forward: crate::api::eager;
        cfg: feature = "autodiff";
        extra_decls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token);
        }
        extra_impls {
            #[doc(hidden)]
            fn __sealed(&self, _: crate::private::Token) {}
        }
    }

    op svd {
        summary: "Singular value decomposition `a = u diag(s) vh`; `SvdShape::Full` returns the full-matrices factors. `svd_into` overwrites one destination per output.";
        operands: (a);
        options: SvdOptions;
        output: Svd<V, R>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `u` and `vh` have the dtype of `a`; `s` is real.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::Svd<WV, WR>;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `svd_into` writes straight into the destinations when all are compact column-major tensors of the output shapes and the options are the defaults (thin); otherwise it computes the decomposition and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves every destination untouched; after a provider failure the contents of the destinations are unspecified.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence)];
        omissions: ["`SvdShape::Full` combined with a non-default `gauge`, `derivative_eps` or `driver` returns `Unsupported`: the full-matrices route has no gauge or derivative regularization yet", "`SvdShape::Full` has no derivative: differentiating through it is unsupported", "lanes (`CpuEngine::with_lanes`): `SvdShape::Thin`, `SvdShape::Full` and the gauge are available", "`svd_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Svd, SvdOptions, SvdShape};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0])?;
let r = a.svd(&mut engine)?;
let w = a.svd_with(&SvdOptions::default().shape(SvdShape::Full), &mut engine)?;
let rt = &r.s;
let wt = &w.u;
assert_eq!(rt.shape(), &[2]);
let s = rt.as_slice::<f64>()?;
assert!((s[0] - 2.0).abs() < 1e-12 && (s[1] - 1.0).abs() < 1e-12);
// `SvdShape::Full` returns the full-matrices `u`.
assert_eq!(wt.shape(), &[3, 3]);

// `svd_into` overwrites the three destinations, whatever they held before.
let mut u = Tensor::from_vec_col_major(vec![3, 2], vec![f64::NAN; 6])?;
let mut s = Tensor::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
let mut vh = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.svd_into(
    &SvdOptions::default(),
    &mut engine,
    Svd { u: Dest::overwrite(&mut u), s: Dest::overwrite(&mut s), vh: Dest::overwrite(&mut vh) },
)?;
assert_eq!(s.as_slice::<f64>()?, rt.as_slice::<f64>()?);
assert_eq!(u.as_slice::<f64>()?, r.u.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, SvdOptions, SvdShape};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0])?;
let r = a.svd()?;
let w = a.svd_with(&SvdOptions::default().shape(SvdShape::Full))?;
let rt = r.s.clone();
let wt = w.u.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2]);
let s = rt.as_slice::<f64>()?;
assert!((s[0] - 2.0).abs() < 1e-12 && (s[1] - 1.0).abs() < 1e-12);
// `SvdShape::Full` returns the full-matrices `u`.
assert_eq!(wt.shape(), &[3, 3]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, SvdOptions, SvdShape};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0])?)?;
    let r = s.svd(&a)?;
    let w = s.svd_with(&a, &SvdOptions::default().shape(SvdShape::Full))?;
    Ok::<_, tenferro_ad::Error>((r.s, w.u))
})?;
let rt = r.value()?;
let wt = w.value()?;
assert_eq!(rt.shape(), &[2]);
let s = rt.as_slice::<f64>()?;
assert!((s[0] - 2.0).abs() < 1e-12 && (s[1] - 1.0).abs() < 1e-12);
// `SvdShape::Full` returns the full-matrices `u`.
assert_eq!(wt.shape(), &[3, 3]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op svdvals {
        summary: "Singular values only, in descending order. `svdvals_into` overwrites a destination.";
        operands: (a);
        options: SvdvalsOptions;
        output: R;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result is real.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: WR;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `svdvals_into` writes straight into `dest` when it is a compact column-major tensor of the shape of the result; otherwise it computes the singular values and copies them in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence)];
        omissions: ["`driver` is a hint for providers that can choose a driver; the current CPU provider ignores it", "`svdvals_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, SvdvalsOptions, SvdDriver};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.svdvals(&mut engine)?;
let w = a.svdvals_with(&SvdvalsOptions::default().driver(SvdDriver::QrBased), &mut engine)?;
let rt = &r;
let wt = &w;
assert_eq!(rt.shape(), &[2]);
let s = rt.as_slice::<f64>()?;
assert!(s[0] > s[1] && s[1] > 0.0);
// The CPU provider ignores the driver hint.
assert_eq!(wt.as_slice::<f64>()?, s);

// `svdvals_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
a.svdvals_into(&SvdvalsOptions::default(), &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, s);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, SvdvalsOptions, SvdDriver};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.svdvals()?;
let w = a.svdvals_with(&SvdvalsOptions::default().driver(SvdDriver::QrBased))?;
let rt = r;
let wt = w;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2]);
let s = rt.as_slice::<f64>()?;
assert!(s[0] > s[1] && s[1] > 0.0);
// The CPU provider ignores the driver hint.
assert_eq!(wt.as_slice::<f64>()?, s);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, SvdvalsOptions, SvdDriver};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.svdvals(&a)?;
    let w = s.svdvals_with(&a, &SvdvalsOptions::default().driver(SvdDriver::QrBased))?;
    Ok::<_, tenferro_ad::Error>((r, w))
})?;
let rt = r.value()?;
let wt = w.value()?;
assert_eq!(rt.shape(), &[2]);
let s = rt.as_slice::<f64>()?;
assert!(s[0] > s[1] && s[1] > 0.0);
// The CPU provider ignores the driver hint.
assert_eq!(wt.as_slice::<f64>()?, s);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op qr {
        summary: "Thin QR factorization `a = q r`. `qr_into` overwrites one destination per output.";
        operands: (a);
        options: QrOptions;
        output: Qr<V>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `q` and `r` have the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::Qr<WV>;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `qr_into` writes straight into the destinations when both are compact column-major tensors of the output shapes (for both `QrGauge::Raw` and `QrGauge::PositiveDiagonal`); otherwise it computes the factorization and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves every destination untouched; after a provider failure the contents of the destinations are unspecified.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): only the default `QrOptions` run in a lane; a non-default gauge returns `Unsupported`", "`qr_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Qr, QrOptions, QrGauge};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.qr(&mut engine)?;
let w = a.qr_with(&QrOptions::default().gauge(QrGauge::PositiveDiagonal), &mut engine)?;
let rt = &r.r;
let wt = &w.r;
assert_eq!(rt.shape(), &[2, 2]);
// `PositiveDiagonal` makes the diagonal of `r` positive.
let r = wt.as_slice::<f64>()?;
assert!(r[0] > 0.0 && r[3] > 0.0);

// `qr_into` overwrites both destinations, whatever they held before.
let mut q = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut rr = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.qr_into(
    &QrOptions::default(),
    &mut engine,
    Qr { q: Dest::overwrite(&mut q), r: Dest::overwrite(&mut rr) },
)?;
assert_eq!(rr.as_slice::<f64>()?, rt.as_slice::<f64>()?);
assert_eq!(q.as_slice::<f64>()?, a.qr(&mut engine)?.q.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, QrOptions, QrGauge};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.qr()?;
let w = a.qr_with(&QrOptions::default().gauge(QrGauge::PositiveDiagonal))?;
let rt = r.r.clone();
let wt = w.r.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2, 2]);
// `PositiveDiagonal` makes the diagonal of `r` positive.
let r = wt.as_slice::<f64>()?;
assert!(r[0] > 0.0 && r[3] > 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, QrOptions, QrGauge};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.qr(&a)?;
    let w = s.qr_with(&a, &QrOptions::default().gauge(QrGauge::PositiveDiagonal))?;
    Ok::<_, tenferro_ad::Error>((r.r, w.r))
})?;
let rt = r.value()?;
let wt = w.value()?;
assert_eq!(rt.shape(), &[2, 2]);
// `PositiveDiagonal` makes the diagonal of `r` positive.
let r = wt.as_slice::<f64>()?;
assert!(r[0] > 0.0 && r[3] > 0.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op householder_qr {
        summary: "Compact Householder QR: an opaque factorization state from which `r`, `q_columns` and `apply_q_left` are extracted.";
        operands: (a);
        options: none;
        output: HouseholderQr<V>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64.";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [];
        destination_class: opaque_state;
        destructive_aliasing: forbidden;
        into_rationale: "Opaque Householder state is not a writable destination (#3366).";
        layout: "The compact factorization takes a compact operand: an owned tensor is read in place, any other operand (a view or a typed tensor) is first made compact by the backend (same placement and dtype). Operands stay on their device; nothing is transferred.";
        errors: [Validation, Unsupported];
        omissions: [
            "lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`",
            "`apply_q_left` (concrete `HouseholderQr<Tensor>` only): no eager or traced form and no automatic differentiation rule; the CPU provider implements it and every other provider returns `Unsupported`",
            "`householder_qr_into` is intentionally omitted: `HouseholderQr` is opaque factorization state whose private buffers are not exposed as writable destinations"
        ];
        signature concrete: "pub fn tenferro_linalg::HouseholderQr<tenferro_tensor::types::Tensor>::apply_q_left(&self, &tenferro_tensor::types::Tensor, tenferro_linalg::QrOptions, &mut dyn tenferro_tensor::backend::Engine) -> tenferro_tensor::error::Result<tenferro_tensor::types::Tensor>";
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, QrOptions};
use tenferro_tensor::{Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.householder_qr(&mut engine)?;
let rt = r.r(QrOptions::default(), &mut engine)?;
assert_eq!(rt.shape(), &[2, 2]);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, QrOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.householder_qr()?;
let rt = r.r(QrOptions::default())?;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, QrOptions};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.householder_qr(&a)?;
    Ok::<_, tenferro_ad::Error>(r.r(QrOptions::default(), s)?)
})?;
let rt = r.value()?;
assert_eq!(rt.shape(), &[2, 2]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op rank_revealing_qr {
        summary: "Column-pivoted QR with a numerical rank: `q`, `r`, `column_permutation` and `rank`. `rank_revealing_qr_into` overwrites one destination per output.";
        operands: (a);
        options: RankRevealingQrOptions;
        output: RankRevealingQrResult<V, I>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `q` and `r` have the dtype of `a`; `column_permutation` and `rank` are i64.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::RankRevealingQrResult<WV, WI>;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `rank_revealing_qr_into` preflights all four destinations before any write; on CPU it writes straight into compact column-major destinations when `options.gauge == QrGauge::Raw` and the operand is non-empty with non-negative strides, and otherwise (non-compact destinations, a non-raw gauge, negative-stride or empty operands, or CUDA) computes the factorization and copies all four outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`rank_revealing_qr_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, RankRevealingQrOptions, RankRevealingQrResult};
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.rank_revealing_qr(&mut engine)?;
let w = a.rank_revealing_qr_with(&RankRevealingQrOptions::default().rtol(1.0e-10), &mut engine)?;
let rt = &r.rank;
let wt = &w.rank;
// A full-rank matrix has numerical rank 2.
assert_eq!(rt.as_slice::<i64>()?, &[2]);
assert_eq!(wt.as_slice::<i64>()?, &[2]);

// `rank_revealing_qr_into` overwrites all four destinations, whatever they held before.
let mut q = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut rr = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut perm = Tensor::from_vec_col_major(vec![2], vec![-1_i64; 2])?;
let mut rank = Tensor::from_vec_col_major(vec![], vec![-1_i64])?;
a.rank_revealing_qr_into(
    &RankRevealingQrOptions::default().rtol(1.0e-10),
    &mut engine,
    RankRevealingQrResult {
        q: Dest::overwrite(&mut q),
        r: Dest::overwrite(&mut rr),
        column_permutation: Dest::overwrite(&mut perm),
        rank: Dest::overwrite(&mut rank),
    },
)?;
assert_eq!(rank.as_slice::<i64>()?, &[2]);
assert_eq!(perm.as_slice::<i64>()?, w.column_permutation.as_slice::<i64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, RankRevealingQrOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.rank_revealing_qr()?;
let w = a.rank_revealing_qr_with(&RankRevealingQrOptions::default().rtol(1.0e-10))?;
let rt = r.rank.clone();
let wt = w.rank.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
// A full-rank matrix has numerical rank 2.
assert_eq!(rt.as_slice::<i64>()?, &[2]);
assert_eq!(wt.as_slice::<i64>()?, &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, RankRevealingQrOptions};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.rank_revealing_qr(&a)?;
    let w = s.rank_revealing_qr_with(&a, &RankRevealingQrOptions::default().rtol(1.0e-10))?;
    Ok::<_, tenferro_ad::Error>((r.rank, w.rank))
})?;
let rt = r.value()?;
let wt = w.value()?;
// A full-rank matrix has numerical rank 2.
assert_eq!(rt.as_slice::<i64>()?, &[2]);
assert_eq!(wt.as_slice::<i64>()?, &[2]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op lu {
        summary: "Partial-pivot LU `a = p l u`; `p` is a permutation matrix and `parity` is the real sign of the permutation. `lu_into` overwrites one destination per output.";
        operands: (a);
        options: none;
        output: Lu<V>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `parity` (+1 or -1) have the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::Lu<WV>;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `lu_into` preflights all four destinations before any write; on CPU it writes straight into compact column-major destinations for non-empty operands with non-negative strides, and otherwise (non-compact destinations, negative-stride or empty operands, or CUDA) computes the factorization and copies all four outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`lu_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Lu};
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.lu(&mut engine)?;
let rt = &r.l;
assert_eq!(rt.shape(), &[2, 2]);
// `l` is unit lower triangular.
assert_eq!(rt.as_slice::<f64>()?[0], 1.0);

// `lu_into` overwrites all four destinations, whatever they held before.
let mut p = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut l = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut u = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut parity = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
a.lu_into(
    &mut engine,
    Lu {
        p: Dest::overwrite(&mut p),
        l: Dest::overwrite(&mut l),
        u: Dest::overwrite(&mut u),
        parity: Dest::overwrite(&mut parity),
    },
)?;
assert_eq!(l.as_slice::<f64>()?, rt.as_slice::<f64>()?);
assert_eq!(u.as_slice::<f64>()?, r.u.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.lu()?;
let rt = r.l.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2, 2]);
// `l` is unit lower triangular.
assert_eq!(rt.as_slice::<f64>()?[0], 1.0);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.lu(&a)?;
    Ok::<_, tenferro_ad::Error>(r.l)
})?;
let rt = r.value()?;
assert_eq!(rt.shape(), &[2, 2]);
// `l` is unit lower triangular.
assert_eq!(rt.as_slice::<f64>()?[0], 1.0);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op full_piv_lu {
        summary: "Complete-pivot LU `p a qᵀ = l u` (`a = pᵀ l u q`) of an `m x n` matrix, square or rectangular: with `k = min(m, n)`, `p` is the `m x m` and `q` the `n x n` permutation matrix, `l` the unit-lower `m x k` and `u` the upper `k x n` factor, and `parity` the real sign of the permutations. `full_piv_lu_into` overwrites one destination per output.";
        operands: (a);
        options: none;
        output: FullPivLu<V, R>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `q` have the dtype of `a`; `parity` (+1 or -1) is real for every input dtype and both routes.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::FullPivLu<WV, WR>;
        layout: "A rank-2 matrix with non-negative strides is read in place; a negative stride or a batched input (rank >= 3) is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred. `full_piv_lu_into` preflights all five destinations before any write; on CPU it writes `p`, `l`, `u` and `q` straight into compact column-major destinations for non-empty operands with non-negative strides (converting the scalar parity through a pooled batch-sized buffer), and otherwise (non-compact destinations, negative-stride or empty operands) computes the factorization and copies all five outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`full_piv_lu_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{FullPivLu, LinalgOps};
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
// A rectangular 3 x 2 input: k = min(3, 2) = 2.
let a = Tensor::from_vec_col_major(vec![3, 2], vec![4.0_f64, 2.0, 1.0, 2.0, 3.0, 5.0])?;
let r = a.full_piv_lu(&mut engine)?;
assert_eq!(r.p.shape(), &[3, 3]);
assert_eq!(r.l.shape(), &[3, 2]);
assert_eq!(r.u.shape(), &[2, 2]);
assert_eq!(r.q.shape(), &[2, 2]);
// Complete pivoting moves the largest entry, 5, to the first pivot.
assert_eq!(r.u.as_slice::<f64>()?[0], 5.0);

// `full_piv_lu_into` overwrites all five destinations, whatever they held before.
let mut p = Tensor::from_vec_col_major(vec![3, 3], vec![f64::NAN; 9])?;
let mut l = Tensor::from_vec_col_major(vec![3, 2], vec![f64::NAN; 6])?;
let mut u = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut q = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut parity = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
a.full_piv_lu_into(
    &mut engine,
    FullPivLu {
        p: Dest::overwrite(&mut p),
        l: Dest::overwrite(&mut l),
        u: Dest::overwrite(&mut u),
        q: Dest::overwrite(&mut q),
        parity: Dest::overwrite(&mut parity),
    },
)?;
assert_eq!(u.as_slice::<f64>()?, r.u.as_slice::<f64>()?);
assert_eq!(parity.as_slice::<f64>()?, r.parity.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.full_piv_lu()?;
let rt = r.u.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.full_piv_lu(&a)?;
    Ok::<_, tenferro_ad::Error>(r.u)
})?;
let rt = r.value()?;
assert_eq!(rt.shape(), &[2, 2]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op full_piv_lu_truncated {
        summary: "Rank-truncated complete-pivot LU `p a qᵀ ≈ l u`: the factorization stops at `max_rank` pivots or at the first pivot that fails the absolute/relative tolerance, and reports the accepted `rank`. With default options it is `full_piv_lu` plus `rank = min(m, n)`. `full_piv_lu_truncated_into` overwrites one destination per output.";
        operands: (a);
        options: FullPivLuTruncation;
        output: FullPivLuTruncated<V, R, I>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `p`, `l`, `u` and `q` have the dtype of `a`; `parity` (+1 or -1) is real for every input; `rank` is i64. `l` is `m x c` and `u` is `c x n` with the capacity `c = min(m, n, max_rank)`; columns of `l` and rows of `u` past an item's rank are zero.";
        layers: [concrete];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::FullPivLuTruncated<WV, WR, WI>;
        layout: "A rank-2 matrix with non-negative strides is read in place; a negative stride or a batched input (rank >= 3) is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred. `full_piv_lu_truncated_into` preflights all six destinations against the declared capacity `c = min(m, n, max_rank)` before any write; on CPU it writes `p`, `l`, `u` and `q` (including the zero-filled unused factor tails past `rank`) straight into compact column-major destinations for non-empty operands with `c > 0` and non-negative strides, and otherwise (non-compact destinations, `c == 0`, negative-stride or empty operands) computes the factorization and copies all six outputs on the same device. The contents of the destinations are unspecified when execution fails after preflight.";
        errors: [Validation, Unsupported];
        omissions: ["traced and eager layers: not available (no derivative is defined for a data-dependent rank)", "CUDA: returns `Unsupported`, as `full_piv_lu` does", "lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`full_piv_lu_truncated_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{FullPivLuTruncated, FullPivLuTruncation, LinalgOps};
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
// A rank-one 3 x 2 matrix: complete pivoting finds the single pivot and stops.
let a = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 4.0, 2.0, 4.0, 8.0])?;
let full = a.full_piv_lu_truncated(&mut engine)?;
assert_eq!(full.rank.as_slice::<i64>()?, &[2]);
let opts = FullPivLuTruncation::default().rel_tol(1.0e-10);
let r = a.full_piv_lu_truncated_with(&opts, &mut engine)?;
assert_eq!(r.rank.as_slice::<i64>()?, &[1]);
// The factors keep the capacity min(3, 2) = 2; the permutations stay full.
assert_eq!(r.l.shape(), &[3, 2]);
assert_eq!(r.u.shape(), &[2, 2]);
assert_eq!(r.p.shape(), &[3, 3]);

// `full_piv_lu_truncated_into` overwrites all six destinations, zeroing unused tails.
let mut p = Tensor::from_vec_col_major(vec![3, 3], vec![f64::NAN; 9])?;
let mut l = Tensor::from_vec_col_major(vec![3, 2], vec![f64::NAN; 6])?;
let mut u = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut q = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
let mut parity = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
let mut rank = Tensor::from_vec_col_major(vec![], vec![-1_i64])?;
a.full_piv_lu_truncated_into(
    &opts,
    &mut engine,
    FullPivLuTruncated {
        p: Dest::overwrite(&mut p),
        l: Dest::overwrite(&mut l),
        u: Dest::overwrite(&mut u),
        q: Dest::overwrite(&mut q),
        parity: Dest::overwrite(&mut parity),
        rank: Dest::overwrite(&mut rank),
    },
)?;
assert_eq!(rank.as_slice::<i64>()?, &[1]);
assert_eq!(l.as_slice::<f64>()?, r.l.as_slice::<f64>()?);
assert_eq!(u.as_slice::<f64>()?, r.u.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
    }
    op full_piv_lu_solve {
        summary: "Solves `a x = b` through the complete-pivot LU of `a`; a rank-deficient system is rejected. `full_piv_lu_solve_into` overwrites a destination.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "`a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "`a` and `b` that are not owned compact tensors (views, typed tensors) are first made compact (same placement and dtype); owned tensors are read in place. Operands stay on their device; nothing is transferred. `full_piv_lu_solve_into` reads a strided operand with non-negative strides in place and writes a single solution straight into `dest` when `dest` is a compact column-major host tensor of the shape of `b`. For a batch with multiple systems, it stages the solutions in pooled scratch and copies them only after every system succeeds. A strided `dest`, a negative-stride or empty operand, a vector right-hand side whose matrix descriptor does not fit inline, or a provider without a destination path uses the allocating solve and a same-device copy. `a` and `b` are never modified. A rejected call or a singular system anywhere in the batch leaves `dest` untouched. CUDA has no complete-pivot solve, so there is no fallback: `full_piv_lu_solve` and `full_piv_lu_solve_into` both return `Unsupported` there, and `dest` is untouched.";
        errors: [Validation, Unsupported, NumericalFailure(Singular)];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`full_piv_lu_solve_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let b = Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?;
let r = a.full_piv_lu_solve(&b, &mut engine)?;
let rt = &r;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// [[4, 2], [2, 3]] x = [1, 2] has the solution [-1/8, 3/4].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], -0.125) && close(x[1], 0.75));

// `full_piv_lu_solve_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![f64::NAN; 2])?;
a.full_piv_lu_solve_into(&b, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let b = trace.from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?;
let r = a.full_piv_lu_solve(&b)?;
let rt = r;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// [[4, 2], [2, 3]] x = [1, 2] has the solution [-1/8, 3/4].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], -0.125) && close(x[1], 0.75));
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let b = s.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?)?;
    let r = s.full_piv_lu_solve(&a, &b)?;
    Ok::<_, tenferro_ad::Error>(r)
})?;
let rt = r.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// [[4, 2], [2, 3]] x = [1, 2] has the solution [-1/8, 3/4].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], -0.125) && close(x[1], 0.75));
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op solve {
        summary: "Solves `a x = b` with a partial-pivot LU of `a`; `solve_into` overwrites a destination.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "`a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "A non-empty rank-2 `a` with a non-empty rank-1 or rank-2 `b` is read in place (`b` is gathered straight into the right-hand side); any other shape or layout is gathered once into compact buffers of the same placement and dtype. `solve_into` writes the solution into `dest` directly when `dest` is a column-major matrix of the shape of `b` (a padded leading dimension is allowed); otherwise it computes the solution and copies it in. Operands and `dest` must be on the same device; nothing is transferred. `a` and `b` are never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.";
        errors: [Validation, Unsupported, NumericalFailure(Singular)];
        omissions: ["`solve_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched", "lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let b = Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?;
let r = a.solve(&b, &mut engine)?;
let rt = &r;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// [[4, 2], [2, 3]] x = [1, 2] has the solution [-1/8, 3/4].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], -0.125) && close(x[1], 0.75));

// `solve_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![f64::NAN; 2])?;
a.solve_into(&b, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let b = trace.from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?;
let r = a.solve(&b)?;
let rt = r;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// [[4, 2], [2, 3]] x = [1, 2] has the solution [-1/8, 3/4].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], -0.125) && close(x[1], 0.75));
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let b = s.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?)?;
    let r = s.solve(&a, &b)?;
    Ok::<_, tenferro_ad::Error>(r)
})?;
let rt = r.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// [[4, 2], [2, 3]] x = [1, 2] has the solution [-1/8, 3/4].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], -0.125) && close(x[1], 0.75));
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op lstsq {
        summary: "Least-squares solution of `a x = b` for a tall or square, full-column-rank `a` (thin QR, then a triangular solve). `lstsq_into` overwrites a destination.";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "`a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "`a` is read like `qr` reads it (rank-2 with non-negative strides in place, otherwise gathered once into a compact buffer of the same placement and dtype); `b` is read in place by the contraction. Operands stay on their device; nothing is transferred. `lstsq_into` runs the same QR and contraction into same-device intermediates; the closing triangular solve writes straight into `dest` when `dest` is a compact column-major host tensor of the shape of `x`, and otherwise (a strided `dest`, an empty system, a provider without a direct write) solves in a same-device temporary and copies it in; CUDA always takes this copy. `dest` must be on the engine's device, which is checked before the QR. `a` and `b` are never modified. A rejected call leaves `dest` untouched; after a provider failure in the triangular solve its contents are unspecified.";
        errors: [Validation, Unsupported];
        omissions: ["an underdetermined (wide, `rows < cols`) system returns a `Validation` error", "lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`lstsq_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0])?;
let b = Tensor::from_vec_col_major(vec![3, 1], vec![1.0_f64, 2.0, 3.0])?;
let r = a.lstsq(&b, &mut engine)?;
let rt = &r;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// The columns of `a` are the first two unit vectors, so x = [1, 2].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], 1.0) && close(x[1], 2.0));

// `lstsq_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![f64::NAN; 2])?;
a.lstsq_into(&b, &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0])?;
let b = trace.from_vec_col_major(vec![3, 1], vec![1.0_f64, 2.0, 3.0])?;
let r = a.lstsq(&b)?;
let rt = r;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// The columns of `a` are the first two unit vectors, so x = [1, 2].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], 1.0) && close(x[1], 2.0));
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0])?)?;
    let b = s.constant_from(Tensor::from_vec_col_major(vec![3, 1], vec![1.0_f64, 2.0, 3.0])?)?;
    let r = s.lstsq(&a, &b)?;
    Ok::<_, tenferro_ad::Error>(r)
})?;
let rt = r.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 1]);
// The columns of `a` are the first two unit vectors, so x = [1, 2].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], 1.0) && close(x[1], 2.0));
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op triangular_solve {
        summary: "Solves a triangular system with `a` (or its transpose) on the chosen side; only the selected triangle of `a` is read. `triangular_solve_into` overwrites a destination.";
        operands: (a, b);
        options: TriangularSolveOptions;
        output: V;
        dtypes: "`a` and `b`: the same dtype, one of f32, f64, Complex32 or Complex64. `x` has that dtype.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "A rank-2 `a` with non-negative strides is read in place and a rank-2 `b` is gathered straight into the right-hand side; any other shape or layout is gathered once into compact buffers of the same placement and dtype. Operands stay on their device; nothing is transferred. `triangular_solve_into` writes the solution straight into `dest` when `dest` is a compact column-major tensor of the shape of `b`; otherwise, and for the adjoint of a complex `a`, it computes the solution and copies it in. `a` and `b` are never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.";
        errors: [Validation, Unsupported, NumericalFailure(Singular)];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`triangular_solve_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, TriangularSolveOptions, MatOp};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 0.0, 3.0])?;
let b = Tensor::from_vec_col_major(vec![2, 1], vec![2.0_f64, 5.0])?;
let r = a.triangular_solve(&b, &mut engine)?;
let w = a.triangular_solve_with(&b, &TriangularSolveOptions::default().op(MatOp::Transpose), &mut engine)?;
let rt = &r;
let wt = &w;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
// The lower triangle of `a` is [[2, 0], [1, 3]]: solving `l x = b` gives [1, 4/3].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], 1.0) && close(x[1], 4.0 / 3.0));
// With `MatOp::Transpose` the system is `l^T x = b`: x = [1/6, 5/3].
let y = wt.as_slice::<f64>()?;
assert!(close(y[0], 1.0 / 6.0) && close(y[1], 5.0 / 3.0));

// `triangular_solve_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![f64::NAN; 2])?;
a.triangular_solve_into(&b, &TriangularSolveOptions::default(), &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, x);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, TriangularSolveOptions, MatOp};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 0.0, 3.0])?;
let b = trace.from_vec_col_major(vec![2, 1], vec![2.0_f64, 5.0])?;
let r = a.triangular_solve(&b)?;
let w = a.triangular_solve_with(&b, &TriangularSolveOptions::default().op(MatOp::Transpose))?;
let rt = r;
let wt = w;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
// The lower triangle of `a` is [[2, 0], [1, 3]]: solving `l x = b` gives [1, 4/3].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], 1.0) && close(x[1], 4.0 / 3.0));
// With `MatOp::Transpose` the system is `l^T x = b`: x = [1/6, 5/3].
let y = wt.as_slice::<f64>()?;
assert!(close(y[0], 1.0 / 6.0) && close(y[1], 5.0 / 3.0));
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, TriangularSolveOptions, MatOp};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 0.0, 3.0])?)?;
    let b = s.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![2.0_f64, 5.0])?)?;
    let r = s.triangular_solve(&a, &b)?;
    let w = s.triangular_solve_with(&a, &b, &TriangularSolveOptions::default().op(MatOp::Transpose))?;
    Ok::<_, tenferro_ad::Error>((r, w))
})?;
let rt = r.value()?;
let wt = w.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
// The lower triangle of `a` is [[2, 0], [1, 3]]: solving `l x = b` gives [1, 4/3].
let x = rt.as_slice::<f64>()?;
assert!(close(x[0], 1.0) && close(x[1], 4.0 / 3.0));
// With `MatOp::Transpose` the system is `l^T x = b`: x = [1/6, 5/3].
let y = wt.as_slice::<f64>()?;
assert!(close(y[0], 1.0 / 6.0) && close(y[1], 5.0 / 3.0));
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op cholesky {
        summary: "Cholesky factor of a Hermitian positive-definite matrix: `l` (lower) or `u = l^H` (upper). `cholesky_into` overwrites a destination.";
        operands: (a);
        options: CholeskyOptions;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `l` has the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `cholesky_into` writes the lower factor straight into `dest` when `dest` is a compact column-major tensor of the shape of `a` (batched inputs included); otherwise, and for the upper factor, it computes the factor and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence)];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`cholesky_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, CholeskyOptions, Uplo};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.cholesky(&mut engine)?;
let w = a.cholesky_with(&CholeskyOptions::default().uplo(Uplo::Lower), &mut engine)?;
let u = a.cholesky_with(&CholeskyOptions::default().uplo(Uplo::Upper), &mut engine)?;
let rt = &r;
let wt = &w;
let ut = &u;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// l = [[2, 0], [1, sqrt(2)]].
let l = rt.as_slice::<f64>()?;
assert!(close(l[0], 2.0) && close(l[1], 1.0) && close(l[3], 2.0_f64.sqrt()));
assert_eq!(wt.as_slice::<f64>()?, l);
// u = l^H = [[2, 1], [0, sqrt(2)]], so `u^H u == a`.
let u = ut.as_slice::<f64>()?;
assert!(close(u[0], 2.0) && close(u[1], 0.0) && close(u[2], 1.0) && close(u[3], 2.0_f64.sqrt()));

// `cholesky_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.cholesky_into(&CholeskyOptions::default(), &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, l);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, CholeskyOptions, Uplo};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.cholesky()?;
let w = a.cholesky_with(&CholeskyOptions::default().uplo(Uplo::Lower))?;
let rt = r;
let wt = w;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// l = [[2, 0], [1, sqrt(2)]].
let l = rt.as_slice::<f64>()?;
assert!(close(l[0], 2.0) && close(l[1], 1.0) && close(l[3], 2.0_f64.sqrt()));
assert_eq!(wt.as_slice::<f64>()?, l);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, CholeskyOptions, Uplo};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.cholesky(&a)?;
    let w = s.cholesky_with(&a, &CholeskyOptions::default().uplo(Uplo::Lower))?;
    Ok::<_, tenferro_ad::Error>((r, w))
})?;
let rt = r.value()?;
let wt = w.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// l = [[2, 0], [1, sqrt(2)]].
let l = rt.as_slice::<f64>()?;
assert!(close(l[0], 2.0) && close(l[1], 1.0) && close(l[3], 2.0_f64.sqrt()));
assert_eq!(wt.as_slice::<f64>()?, l);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op eig {
        summary: "General eigendecomposition `a v = v diag(values)`; eigenvectors have unit 2-norm. `eig_into` overwrites one destination per output.";
        operands: (a);
        options: none;
        output: Eig<C>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `values` and `vectors` are complex (Complex32 for f32 and Complex32 input, Complex64 otherwise).";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::Eig<WC>;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3) on the `eig` route, is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `eig_into` validates both destinations (shape, dtype, placement, writability, engine residency and non-overlap) before any write; on CPU its direct path handles compact column-major host destinations for non-empty inputs with non-negative strides, reading a batched input in place and computing the decomposition and eigenvector normalization in pooled scratch before copying both outputs into the destinations, and only its fallback path gathers a batched input into a compact buffer, computes the decomposition on the same device, and copies each output in. A failing decomposition or normalization leaves the destinations unchanged.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence), NumericalFailure(NonFinite)];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`eig_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{Eig, LinalgOps};
use tenferro_tensor::{Complex64, Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eig(&mut engine)?;
let rt = &r.values;
assert_eq!(rt.shape(), &[2]);

// `eig_into` overwrites both complex destinations, whatever they held before.
let nan = Complex64::new(f64::NAN, f64::NAN);
let mut values = Tensor::from_vec_col_major(vec![2], vec![nan; 2])?;
let mut vectors = Tensor::from_vec_col_major(vec![2, 2], vec![nan; 4])?;
a.eig_into(
    &mut engine,
    Eig {
        values: Dest::overwrite(&mut values),
        vectors: Dest::overwrite(&mut vectors),
    },
)?;
assert_eq!(values.as_slice::<Complex64>()?, rt.as_slice::<Complex64>()?);
assert_eq!(vectors.as_slice::<Complex64>()?, r.vectors.as_slice::<Complex64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};
use tenferro_tensor::{Complex64};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eig()?;
let rt = r.values.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor, Complex64};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.eig(&a)?;
    Ok::<_, tenferro_ad::Error>(r.values)
})?;
let rt = r.value()?;
assert_eq!(rt.shape(), &[2]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op eigvals {
        summary: "Eigenvalues of a general matrix, as complex numbers. `eigvals_into` overwrites a destination.";
        operands: (a);
        options: none;
        output: C;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result is complex.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: WC;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3) on the `eigvals` route, is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigvals_into` validates `dest` (shape, dtype, placement, writability, engine residency and non-overlap) before any write; on CPU its direct path writes straight into a compact column-major host destination for non-empty single-matrix inputs with non-negative strides, reads a batched input in place and computes its eigenvalues into pooled scratch before copying them in, and only its fallback path gathers a batched input into a compact buffer, computes the eigenvalues on the same device, and copies them in. A failing decomposition leaves the destination unchanged.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence), NumericalFailure(NonFinite)];
        omissions: ["lanes (`CpuEngine::with_lanes`): `eigvals_into` is not available; returns `Unsupported`", "`eigvals_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eigvals(&mut engine)?;
let rt = &r;
assert_eq!(rt.shape(), &[2]);

// `eigvals_into` overwrites the complex destination, whatever it held before.
let nan = Complex64::new(f64::NAN, f64::NAN);
let mut values = Tensor::from_vec_col_major(vec![2], vec![nan; 2])?;
a.eigvals_into(&mut engine, Dest::overwrite(&mut values))?;
assert_eq!(values.as_slice::<Complex64>()?, rt.as_slice::<Complex64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};
use tenferro_tensor::{Complex64};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eigvals()?;
let rt = r;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
assert_eq!(rt.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor, Complex64};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.eigvals(&a)?;
    Ok::<_, tenferro_ad::Error>(r)
})?;
let rt = r.value()?;
assert_eq!(rt.shape(), &[2]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op eigh {
        summary: "Eigendecomposition of a Hermitian matrix (the triangle named by `EighOptions::uplo` is read, lower by default); `values` are real and ascending. `eigh_into` overwrites one destination per output.";
        operands: (a);
        options: EighOptions;
        output: Eigh<V, R>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `vectors` has the dtype of `a`; `values` is real.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::Eigh<WV, WR>;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigh_into` writes straight into the destinations when both are compact column-major tensors of the output shapes and the options are the defaults; otherwise it computes the decomposition and copies it in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves every destination untouched; after a provider failure the contents of the destinations are unspecified.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence)];
        omissions: ["`driver` is a hint for providers that can choose a driver; the current CPU provider ignores it", "lanes (`CpuEngine::with_lanes`): `EighOptions::uplo(Uplo::Upper)` returns `Unsupported`; the lane provider reads the lower triangle and a lane cannot conjugate and transpose the operand", "`eigh_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Eigh, EighOptions, EighGauge};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eigh(&mut engine)?;
let w = a.eigh_with(&EighOptions::default().gauge(EighGauge::CanonicalPivot), &mut engine)?;
let rt = &r.values;
let wt = &w.values;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2]);
// The eigenvalues of [[4, 2], [2, 3]] are (7 -+ sqrt(17)) / 2, ascending.
let v = rt.as_slice::<f64>()?;
assert!(close(v[0], (7.0 - 17.0_f64.sqrt()) / 2.0) && close(v[1], (7.0 + 17.0_f64.sqrt()) / 2.0));
assert_eq!(wt.shape(), &[2]);

// `eigh_into` overwrites both destinations, whatever they held before.
let mut values = Tensor::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
let mut vectors = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.eigh_into(
    &EighOptions::default(),
    &mut engine,
    Eigh { values: Dest::overwrite(&mut values), vectors: Dest::overwrite(&mut vectors) },
)?;
assert_eq!(values.as_slice::<f64>()?, v);
assert_eq!(vectors.as_slice::<f64>()?, r.vectors.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, EighOptions, EighGauge};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eigh()?;
let w = a.eigh_with(&EighOptions::default().gauge(EighGauge::CanonicalPivot))?;
let rt = r.values.clone();
let wt = w.values.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2]);
// The eigenvalues of [[4, 2], [2, 3]] are (7 -+ sqrt(17)) / 2, ascending.
let v = rt.as_slice::<f64>()?;
assert!(close(v[0], (7.0 - 17.0_f64.sqrt()) / 2.0) && close(v[1], (7.0 + 17.0_f64.sqrt()) / 2.0));
assert_eq!(wt.shape(), &[2]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, EighOptions, EighGauge};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.eigh(&a)?;
    let w = s.eigh_with(&a, &EighOptions::default().gauge(EighGauge::CanonicalPivot))?;
    Ok::<_, tenferro_ad::Error>((r.values, w.values))
})?;
let rt = r.value()?;
let wt = w.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2]);
// The eigenvalues of [[4, 2], [2, 3]] are (7 -+ sqrt(17)) / 2, ascending.
let v = rt.as_slice::<f64>()?;
assert!(close(v[0], (7.0 - 17.0_f64.sqrt()) / 2.0) && close(v[1], (7.0 + 17.0_f64.sqrt()) / 2.0));
assert_eq!(wt.shape(), &[2]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op eigvalsh {
        summary: "Eigenvalues of a Hermitian matrix (the lower triangle is read), real and ascending. `eigvalsh_into` overwrites a destination.";
        operands: (a);
        options: EigvalshOptions;
        output: R;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result is real.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: WR;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. In a lane (`CpuEngine::with_lanes`), a negative-stride input is gathered once into the lane's pool; zero steady-state allocation is promised only for non-negative strides. A batched operand is read in place in a lane. `eigvalsh_into` writes straight into `dest` when it is a compact column-major tensor of the shape of the result; otherwise it computes the eigenvalues and copies them in. `a` is never modified. A rejected call (including an unsupported destination mode, shape, dtype, placement or storage overlap) leaves `dest` untouched; after a provider failure the contents of `dest` are unspecified.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence)];
        omissions: ["`driver` is a hint for providers that can choose a driver; the current CPU provider ignores it", "`eigvalsh_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, EigvalshOptions, EighDriver};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eigvalsh(&mut engine)?;
let w = a.eigvalsh_with(&EigvalshOptions::default().driver(EighDriver::Jacobi), &mut engine)?;
let rt = &r;
let wt = &w;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2]);
let v = rt.as_slice::<f64>()?;
assert!(close(v[0], (7.0 - 17.0_f64.sqrt()) / 2.0) && close(v[1], (7.0 + 17.0_f64.sqrt()) / 2.0));
// The CPU provider ignores the driver hint.
assert_eq!(wt.as_slice::<f64>()?, v);

// `eigvalsh_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
a.eigvalsh_into(&EigvalshOptions::default(), &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, v);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, EigvalshOptions, EighDriver};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.eigvalsh()?;
let w = a.eigvalsh_with(&EigvalshOptions::default().driver(EighDriver::Jacobi))?;
let rt = r;
let wt = w;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2]);
let v = rt.as_slice::<f64>()?;
assert!(close(v[0], (7.0 - 17.0_f64.sqrt()) / 2.0) && close(v[1], (7.0 + 17.0_f64.sqrt()) / 2.0));
// The CPU provider ignores the driver hint.
assert_eq!(wt.as_slice::<f64>()?, v);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, EigvalshOptions, EighDriver};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.eigvalsh(&a)?;
    let w = s.eigvalsh_with(&a, &EigvalshOptions::default().driver(EighDriver::Jacobi))?;
    Ok::<_, tenferro_ad::Error>((r, w))
})?;
let rt = r.value()?;
let wt = w.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2]);
let v = rt.as_slice::<f64>()?;
assert!(close(v[0], (7.0 - 17.0_f64.sqrt()) / 2.0) && close(v[1], (7.0 + 17.0_f64.sqrt()) / 2.0));
// The CPU provider ignores the driver hint.
assert_eq!(wt.as_slice::<f64>()?, v);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op slogdet {
        summary: "Sign and natural log of the absolute determinant of a square matrix. `slogdet_into` overwrites one destination per output.";
        operands: (a);
        options: none;
        output: Slogdet<V, R>;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. `sign` has the dtype of `a`; `log_abs_det` is real.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: crate::Slogdet<WV, WR>;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `slogdet_into` validates both destinations (scalar or batched shape, dtype, placement, writability, engine residency and non-overlap) before any write, computes the result on the same device through the `slogdet` route, and copies `sign` and `log_abs_det` into their destinations.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`slogdet_into` accepts only `Dest::Overwrite` (for every destination); `Accumulate` and `Scaled` return `Unsupported` before any destination is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Slogdet};
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.slogdet(&mut engine)?;
let rt = &r.log_abs_det;
assert!(rt.shape().is_empty());
// det = 4 * 3 - 2 * 2 = 8.
assert!((rt.as_slice::<f64>()?[0] - 8.0_f64.ln()).abs() < 1e-12);

// `slogdet_into` overwrites both destinations, whatever they held before.
let mut sign = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
let mut log_abs_det = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
a.slogdet_into(
    &mut engine,
    Slogdet {
        sign: Dest::overwrite(&mut sign),
        log_abs_det: Dest::overwrite(&mut log_abs_det),
    },
)?;
assert_eq!(sign.as_slice::<f64>()?, r.sign.as_slice::<f64>()?);
assert_eq!(log_abs_det.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.slogdet()?;
let rt = r.log_abs_det.clone();

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
assert!(rt.shape().is_empty());
// det = 4 * 3 - 2 * 2 = 8.
assert!((rt.as_slice::<f64>()?[0] - 8.0_f64.ln()).abs() < 1e-12);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.slogdet(&a)?;
    Ok::<_, tenferro_ad::Error>(r.log_abs_det)
})?;
let rt = r.value()?;
assert!(rt.shape().is_empty());
// det = 4 * 3 - 2 * 2 = 8.
assert!((rt.as_slice::<f64>()?[0] - 8.0_f64.ln()).abs() < 1e-12);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op det {
        summary: "Determinant of a square matrix, computed as `sign * exp(log_abs_det)`. `det_into` overwrites a destination.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the computation. Operands stay on their device; nothing is transferred. `det_into` validates `dest` (scalar or batched shape, dtype, placement, writability, engine residency and non-overlap) before any write, computes the determinant on the same device through the `det` route, and copies it into `dest`.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`det_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.det(&mut engine)?;
let rt = &r;
assert!(rt.shape().is_empty());
assert!((rt.as_slice::<f64>()?[0] - 8.0).abs() < 1e-10);

// `det_into` overwrites the scalar destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
a.det_into(&mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.det()?;
let rt = r;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
assert!(rt.shape().is_empty());
assert!((rt.as_slice::<f64>()?[0] - 8.0).abs() < 1e-10);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.det(&a)?;
    Ok::<_, tenferro_ad::Error>(r)
})?;
let rt = r.value()?;
assert!(rt.shape().is_empty());
assert!((rt.as_slice::<f64>()?[0] - 8.0).abs() < 1e-10);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op inv {
        summary: "Inverse of a square matrix (a solve against the identity). `inv_into` overwrites a destination.";
        operands: (a);
        options: none;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "A rank-2 `a` is read in place by the solve (the identity right-hand side is allocated compact); any other shape or layout is gathered once into a compact buffer of the same placement and dtype. Operands stay on their device; nothing is transferred. `inv_into` allocates the identity and solves straight into `dest` when `a` is a non-empty rank-2 matrix and `dest` is a column-major host matrix (a leading dimension is allowed); a batched `a`, any other `dest` layout or a provider without a direct write computes the inverse in a same-device temporary and copies it in; CUDA always takes this copy. `dest` must be on the engine's device, which is checked before the solve. `a` is never modified. A rejected call leaves `dest` untouched. On the CPU a singular `a` is a `NumericalFailure` and also leaves `dest` untouched; the CUDA solve does not check singularity, so a singular `a` there reports no error and `dest` receives non-finite or meaningless values.";
        errors: [Validation, Unsupported, NumericalFailure(Singular)];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`inv_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.inv(&mut engine)?;
let rt = &r;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// inv([[4, 2], [2, 3]]) = [[3, -2], [-2, 4]] / 8.
let m = rt.as_slice::<f64>()?;
assert!(close(m[0], 0.375) && close(m[1], -0.25) && close(m[3], 0.5));

// `inv_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.inv_into(&mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.inv()?;
let rt = r;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// inv([[4, 2], [2, 3]]) = [[3, -2], [-2, 4]] / 8.
let m = rt.as_slice::<f64>()?;
assert!(close(m[0], 0.375) && close(m[1], -0.25) && close(m[3], 0.5));
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let r = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.inv(&a)?;
    Ok::<_, tenferro_ad::Error>(r)
})?;
let rt = r.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// inv([[4, 2], [2, 3]]) = [[3, -2], [-2, 4]] / 8.
let m = rt.as_slice::<f64>()?;
assert!(close(m[0], 0.375) && close(m[1], -0.25) && close(m[3], 0.5));
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op pinv {
        summary: "Moore-Penrose pseudoinverse through the SVD; singular values below `rtol * max(s)` are dropped. `pinv_into` overwrites a destination.";
        operands: (a);
        options: PinvOptions;
        output: V;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result has the dtype of `a`.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "A rank-2 matrix with non-negative strides (compact, transposed or any strided view) is read in place; a negative stride, or a batched input (rank >= 3), is gathered once into a compact buffer of the same placement and dtype before the SVD. Operands stay on their device; nothing is transferred. `pinv_into` runs the same SVD and scaling into same-device intermediates; the closing contraction overwrites `dest` through the engine's destination-aware `dot_general`, which on the CPU writes compact and strided destinations directly. On a CUDA session the contraction computes its result in a same-device temporary and copies it into `dest` only after the contraction succeeds, so an error leaves `dest` untouched; a CUDA destination view wider than the dot copy ABI's rank limit, or a destination the CUDA engine does not own, is refused before the SVD. `dest` must be on the engine's device, which is checked before the SVD. `a` is never modified. A rejected call or a non-converged SVD leaves `dest` untouched.";
        errors: [Validation, Unsupported, NumericalFailure(NonConvergence)];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`pinv_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, PinvOptions};
use tenferro_tensor::{Tensor, Dest};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.pinv(&mut engine)?;
let w = a.pinv_with(&PinvOptions::default().rtol(Some(1.0e-10)), &mut engine)?;
let rt = &r;
let wt = &w;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// The matrix is invertible, so the pseudoinverse is the inverse.
let m = rt.as_slice::<f64>()?;
assert!(close(m[0], 0.375) && close(m[1], -0.25) && close(m[3], 0.5));
assert!(close(wt.as_slice::<f64>()?[0], 0.375));

// `pinv_into` overwrites the destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
a.pinv_into(&PinvOptions::default(), &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, PinvOptions};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.pinv()?;
let w = a.pinv_with(&PinvOptions::default().rtol(Some(1.0e-10)))?;
let rt = r;
let wt = w;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// The matrix is invertible, so the pseudoinverse is the inverse.
let m = rt.as_slice::<f64>()?;
assert!(close(m[0], 0.375) && close(m[1], -0.25) && close(m[3], 0.5));
assert!(close(wt.as_slice::<f64>()?[0], 0.375));
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, PinvOptions};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.pinv(&a)?;
    let w = s.pinv_with(&a, &PinvOptions::default().rtol(Some(1.0e-10)))?;
    Ok::<_, tenferro_ad::Error>((r, w))
})?;
let rt = r.value()?;
let wt = w.value()?;
let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
assert_eq!(rt.shape(), &[2, 2]);
// The matrix is invertible, so the pseudoinverse is the inverse.
let m = rt.as_slice::<f64>()?;
assert!(close(m[0], 0.375) && close(m[1], -0.25) && close(m[3], 0.5));
assert!(close(wt.as_slice::<f64>()?[0], 0.375));
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op norm {
        summary: "Vector or matrix norm over the chosen axes, selected by `NormOrd`; `NormOrd::Zero` counts entries `!= 0` (NaN counts as nonzero). `norm_into` overwrites a destination.";
        operands: (a);
        options: NormOptions;
        output: R;
        dtypes: "`a`: f32, f64, Complex32 or Complex64. The result is real.";
        layers: [concrete, traced, eager];
        into: [overwrite];
        target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        dest: WR;
        layout: "`NormOrd::Frobenius` over all axes of a strided operand is one fused pass that reads it in place; the other orders read the operand through strided reductions, and a matrix norm over axes that are not the leading two first moves them to the front (a layout change of the same placement and dtype). Operands stay on their device; nothing is transferred. `norm_into` validates options and `dest` (scalar or reduced shape, real magnitude dtype, placement, writability, engine residency and non-overlap) before any write, computes the norm on the same device through the `norm` route, and copies it into `dest`.";
        errors: [Validation, Unsupported];
        omissions: ["lanes (`CpuEngine::with_lanes`): not available; returns `Unsupported`", "`norm_into` accepts only `Dest::Overwrite`; `Accumulate` and `Scaled` return `Unsupported` before `dest` is touched"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, NormOptions, NormOrd};
use tenferro_tensor::{Dest, Tensor};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.norm(&mut engine)?;
let w = a.norm_with(&NormOptions::default().ord(NormOrd::Inf), &mut engine)?;
let rt = &r;
let wt = &w;
assert!(rt.shape().is_empty());
// Frobenius norm: sqrt(4^2 + 2^2 + 2^2 + 3^2).
assert!((rt.as_slice::<f64>()?[0] - 33.0_f64.sqrt()).abs() < 1e-12);
// The infinity norm is the largest absolute row sum.
assert!((wt.as_slice::<f64>()?[0] - 6.0).abs() < 1e-12);

// `norm_into` overwrites the real destination, whatever it held before.
let mut out = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
a.norm_into(&NormOptions::default(), &mut engine, Dest::overwrite(&mut out))?;
assert_eq!(out.as_slice::<f64>()?, rt.as_slice::<f64>()?);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::{TracedLinalgOps, NormOptions, NormOrd};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
let r = a.norm()?;
let w = a.norm_with(&NormOptions::default().ord(NormOrd::Inf))?;
let rt = r;
let wt = w;

// Build the graph, then run it.
let program = GraphCompiler::new().compile(&[&rt, &wt], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    tenferro_cpu::runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let mut outputs = outputs.into_iter();
let rt = outputs.next().ok_or("missing first output")?.into_tensor(&mut engine)?;
let wt = outputs.next().ok_or("missing second output")?.into_tensor(&mut engine)?;
assert!(rt.shape().is_empty());
// Frobenius norm: sqrt(4^2 + 2^2 + 2^2 + 3^2).
assert!((rt.as_slice::<f64>()?[0] - 33.0_f64.sqrt()).abs() < 1e-12);
// The infinity norm is the largest absolute row sum.
assert!((wt.as_slice::<f64>()?[0] - 6.0).abs() < 1e-12);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, NormOptions, NormOrd};
use tenferro_tensor::{Tensor};

let runtime = EagerRuntime::new()?;
let (r, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?)?;
    let r = s.norm(&a)?;
    let w = s.norm_with(&a, &NormOptions::default().ord(NormOrd::Inf))?;
    Ok::<_, tenferro_ad::Error>((r, w))
})?;
let rt = r.value()?;
let wt = w.value()?;
assert!(rt.shape().is_empty());
// Frobenius norm: sqrt(4^2 + 2^2 + 2^2 + 3^2).
assert!((rt.as_slice::<f64>()?[0] - 33.0_f64.sqrt()).abs() < 1e-12);
// The infinity norm is the largest absolute row sum.
assert!((wt.as_slice::<f64>()?[0] - 6.0).abs() < 1e-12);
# Ok::<(), tenferro_ad::Error>(())"#;
    }
    op outer {
        summary: "Outer product of two rank-1 tensors: `out[i, j] = a[i] * b[j]` (neither operand is conjugated).";
        operands: (a, b);
        options: none;
        output: V;
        dtypes: "Same dtype rules as `dot_general` on the same surface (concrete requires matching dtypes; traced and eager follow `dot_general`). Typed inputs require `LinalgScalar` (f32, f64, Complex32, Complex64).";
        layers: [concrete, traced, eager];
        into: [];
        target_into: [overwrite, accumulate, scaled];
        into_rationale: "Overwrite, accumulate and scaled destinations not yet implemented; remaining scope is the concrete `outer_into` composed from `dot_general_into`, tracked in #3349.";
        destination_class: materializing;
        destructive_aliasing: forbidden;
        layout: "Composed from `dot_general` with no contracting and no batch dimensions; operands stay on their device and are read through `TensorRead`. Symbolic extents of both rank-1 operands are carried into the traced `[m, n]` result.";
        errors: [Validation, Unsupported];
        omissions: ["rank-1 operands only; batched products use `dot_general` directly"];
        example concrete: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
let b = Tensor::from_vec_col_major(vec![3], vec![3.0_f64, 4.0, 5.0])?;
let y = a.outer(&b, &mut engine)?;
assert_eq!(y.shape(), &[2, 3]);
assert_eq!(y.as_slice::<f64>()?, &[3.0, 6.0, 4.0, 8.0, 5.0, 10.0]);
# Ok::<(), tenferro_tensor::Error>(())"#;
        example traced: r#"use tenferro_cpu::CpuEngine;
use tenferro_linalg::TracedLinalgOps;
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

let trace = TraceContext::new();
let a = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
let b = trace.from_vec_col_major(vec![3], vec![3.0_f64, 4.0, 5.0])?;
let y = a.outer(&b)?;

let program = GraphCompiler::new().compile(&[&y], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = {
    let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
    runtime.run(&mut engines, &prepared, &[])?
};
let out = outputs.into_iter().next().ok_or("missing output")?.into_tensor(&mut engine)?;
assert_eq!(out.shape(), &[2, 3]);
assert_eq!(out.as_slice::<f64>()?, &[3.0, 6.0, 4.0, 8.0, 5.0, 10.0]);
# Ok::<(), Box<dyn std::error::Error>>(())"#;
        example eager: r#"use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::EagerLinalgOps;
use tenferro_tensor::Tensor;

let runtime = EagerRuntime::new()?;
let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
    let a = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let b = s.constant_from(Tensor::from_vec_col_major(vec![3], vec![3.0_f64, 4.0, 5.0])?)?;
    s.outer(&a, &b)
})?;
let out = y.value()?;
assert_eq!(out.shape(), &[2, 3]);
assert_eq!(out.as_slice::<f64>()?, &[3.0, 6.0, 4.0, 8.0, 5.0, 10.0]);
# Ok::<(), tenferro_ad::Error>(())"#;
    }

    exceptions {
        E08 {
            symbols: [
                "tenferro_linalg::svd_with_exec",
                "tenferro_linalg::svd_values_with_exec",
                "tenferro_linalg::qr_with_exec",
                "tenferro_linalg::eigh_with_exec",
                "tenferro_linalg::eigh_values_with_exec",
                "tenferro_linalg::eig_values_with_exec"
            ];
            scope: "free functions that run a factorization on a borrowed execution bundle and buffer pool";
            category: "legacy | free function";
            owner_module: "tenferro_linalg::with_exec";
            reason: "retired: replaced by CpuEngine::with_lanes, which hands each lane an engine that runs the ordinary grammar (view.svd_with(&opts, lane)); the six entries were added for #2462 to split threads into lanes";
            verification: "retired: the P7 prototype verified lifetime, buffer reuse, nesting and concurrency, and no retention after the call; the lane route keeps the steady-state allocation counts of the former entries";
            exit_condition: "met: the six functions, their module and the Borrowed-Exec section of the crate docs were removed (#2552 S3); lanes and the grammar replace them";
            status: retired;
        }
    }
}
