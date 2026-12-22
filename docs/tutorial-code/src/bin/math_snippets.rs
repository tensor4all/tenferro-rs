//! Compiled documentation snippets for issue #1609.

// INVARIANT: Independent documentation examples intentionally leave some imports,
// variables, and helper mains unused when compiled as one family binary.
#![allow(
    dead_code,
    unused_imports,
    unused_variables,
    unused_mut,
    clippy::needless_borrow
)]

#[rustfmt::skip]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    snippet_linear_algebra_1()?;

    // snippet source: docs/guides/linear-algebra.md:101
    fn snippet_linear_algebra_1() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_1
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_runtime::Tensor;

let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 0.0, 0.0, 9.0])?;
let b = Tensor::from_vec_col_major(vec![2, 1], vec![8.0_f64, 27.0])?;
let mut engine = CpuEngine::serial();
let x = a.solve(&b, &mut engine)?;

assert_eq!(x.shape(), &[2, 1]);
assert_eq!(x.as_slice::<f64>()?, &[2.0, 3.0]);
        // snippet-end:linear_algebra_1
        Ok(())
    }

    snippet_linear_algebra_conjugated()?;

    // snippet source: docs/guides/linear-algebra.md (conjugated products)
    fn snippet_linear_algebra_conjugated() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_conjugated
use num_complex::Complex64 as C;
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{CoreOps, DotGeneralConfig, TypedTensor};
use tenferro_tensor::{Conj, DotGeneralOptions};

let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let a = TypedTensor::<C>::from_vec_col_major(
    vec![2, 2],
    vec![C::new(1.0, 1.0), C::new(0.0, 2.0), C::new(3.0, 0.0), C::new(1.0, -1.0)],
)?;
let b = TypedTensor::<C>::from_vec_col_major(
    vec![2, 2],
    vec![C::new(1.0, 0.0), C::new(2.0, 0.0), C::new(0.0, 1.0), C::new(0.0, 0.0)],
)?;
let contract = |lhs: usize, rhs: usize| DotGeneralConfig {
    lhs_contracting_dims: [lhs].as_slice().into(),
    rhs_contracting_dims: [rhs].as_slice().into(),
    lhs_batch_dims: [].as_slice().into(),
    rhs_batch_dims: [].as_slice().into(),
};

// A^H B: contract the rows of both operands, conjugate the left one.
let ah_b = a.dot_general_with(
    &b,
    contract(0, 0),
    &DotGeneralOptions::default().lhs(Conj::Yes),
    &mut engine,
)?;
// A B^H: contract the columns of both operands, conjugate the right one.
let a_bh = a.dot_general_with(
    &b,
    contract(1, 1),
    &DotGeneralOptions::default().rhs(Conj::Yes),
    &mut engine,
)?;

// The same products through an explicitly built adjoint, for comparison only:
// this is the copy the options above avoid.
let a_h = a.conj(&mut engine)?.transpose(&[1, 0], &mut engine)?;
let b_h = b.conj(&mut engine)?.transpose(&[1, 0], &mut engine)?;
assert_eq!(ah_b.host_data()?, a_h.matmul(&b, &mut engine)?.host_data()?);
assert_eq!(a_bh.host_data()?, a.matmul(&b_h, &mut engine)?.host_data()?);

// Eager tier: the session method takes the same options. Untracked operands
// use the conjugating kernel; tracked operands record an explicit `conj` for
// reverse-mode AD.
let runtime = tenferro_ad::EagerRuntime::new()?;
let (a, b) = (tenferro_ad::Tensor::from_typed(a), tenferro_ad::Tensor::from_typed(b));
let eager_ah_b = runtime.with_eager_session(&mut engine, |s| {
    let a = s.constant_from(a)?;
    let b = s.constant_from(b)?;
    s.dot_general_with(&a, &b, contract(0, 0), &DotGeneralOptions::default().lhs(Conj::Yes))
})?;
assert_eq!(eager_ah_b.value()?.as_slice::<C>()?, ah_b.host_data()?);
        // snippet-end:linear_algebra_conjugated
        Ok(())
    }

    snippet_linear_algebra_2()?;

    // snippet source: docs/guides/linear-algebra.md:118
    fn snippet_linear_algebra_2() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_2
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 1.0, 1.0, 3.0])?;
let mut engine = CpuEngine::serial();
let factor = a.cholesky(&mut engine)?;
let factor_t = factor.transpose(&[1, 0], &mut engine)?;
let reconstructed = factor.matmul(&factor_t, &mut engine)?;

assert_eq!(factor.shape(), &[2, 2]);
assert_eq!(a.shape(), &[2, 2]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
        // snippet-end:linear_algebra_2
        Ok(())
    }

    snippet_linear_algebra_3()?;

    // snippet source: docs/guides/linear-algebra.md:157
    fn snippet_linear_algebra_3() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_3
use tenferro_ad::AdContext;

let ad = AdContext::builder()
    .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules()?)?
    .build()?;
        // snippet-end:linear_algebra_3
        Ok(())
    }

    snippet_linear_algebra_4()?;

    // snippet source: docs/guides/linear-algebra.md:169
    fn snippet_linear_algebra_4() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_4
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Svd};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 2.0, 4.0])?;
let mut engine = CpuEngine::serial();
let Svd { u, s, vh: vt } = a.svd(&mut engine)?;

assert_eq!(u.shape(), &[2, 2]);
assert_eq!(vt.shape(), &[2, 2]);

let s_values = s.as_slice::<f64>()?;
let sigma = Tensor::from_vec_col_major(
    vec![2, 2],
    vec![s_values[0], 0.0, 0.0, s_values[1]],
)?;
let us = u.matmul(&sigma, &mut engine)?;
let reconstructed = us.matmul(&vt, &mut engine)?;

assert_eq!(a.shape(), &[2, 2]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
        // snippet-end:linear_algebra_4
        Ok(())
    }

    snippet_linear_algebra_5()?;

    // snippet source: docs/guides/linear-algebra.md:210
    fn snippet_linear_algebra_5() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_5
use tenferro_linalg::{Svd, SvdGauge, SvdOptions, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![3, 3],
    vec![
        3.0_f64, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 1.0,
    ],
)?;
let Svd { u, s, vh: vt } = a
    .svd_with(&SvdOptions::default()
            .gauge(SvdGauge::CanonicalPivot)
            .derivative_eps(1.0e-10))?;

let rank = 2;
let u_rank2 = u.slice_axis(1, 0..rank)?;
let s_rank2 = s.slice_axis(0, 0..rank)?;
let vt_rank2 = vt.slice_axis(0, 0..rank)?;

assert_eq!(u_rank2.concrete_shape()?, vec![3, 2]);
assert_eq!(s_rank2.concrete_shape()?, vec![2]);
assert_eq!(vt_rank2.concrete_shape()?, vec![2, 3]);
        // snippet-end:linear_algebra_5
        Ok(())
    }

    snippet_linear_algebra_svd_driver()?;

    // snippet source: docs/guides/linear-algebra.md:276
    fn snippet_linear_algebra_svd_driver() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_svd_driver
use tenferro_linalg::{Svd, SvdDriver, SvdOptions, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![3, 2],
    vec![
        3.0_f64, 1.0, 0.5,
        -2.0, 0.25, 1.5,
    ],
)?;
// Forces cuSOLVER `gesvd` on CUDA; CPU providers ignore the driver.
let Svd { u, s, vh: vt } = a.svd_with(&SvdOptions::default().driver(SvdDriver::QrBased))?;

assert_eq!(u.concrete_shape()?, vec![3, 2]);
assert_eq!(s.concrete_shape()?, vec![2]);
assert_eq!(vt.concrete_shape()?, vec![2, 2]);
        // snippet-end:linear_algebra_svd_driver
        Ok(())
    }

    snippet_linear_algebra_eigh_driver()?;

    // snippet source: docs/guides/linear-algebra.md
    fn snippet_linear_algebra_eigh_driver() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_eigh_driver
use tenferro_linalg::{Eigh, EighDriver, EighOptions, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

// A batch of two 2x2 symmetric matrices, batch on the trailing axis.
let a = trace.from_vec_col_major(
    vec![2, 2, 2],
    vec![
        2.0_f64, 0.5, 0.5, 3.0,
        4.0, -0.25, -0.25, 1.0,
    ],
)?;
// On CUDA this reaches `syevjBatched`: one launch for the whole batch.
// CPU providers ignore the driver.
let Eigh { values, vectors } =
    a.eigh_with(&EighOptions::default().driver(EighDriver::Jacobi))?;

assert_eq!(values.concrete_shape()?, vec![2, 2]);
assert_eq!(vectors.concrete_shape()?, vec![2, 2, 2]);
        // snippet-end:linear_algebra_eigh_driver
        Ok(())
    }

    snippet_linear_algebra_6()?;

    // snippet source: docs/guides/linear-algebra.md:244
    fn snippet_linear_algebra_6() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_6
use tenferro_linalg::{Svd, TracedLinalgOps};
use tenferro_runtime::{TraceContext, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![3, 3],
    vec![
        3.0_f64, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 1.0,
    ],
)?;
let Svd { u: _u, s, vh: _vt } = a.svd()?;
let repeated = s.take_axis(0, &[0, 1, 0])?;

assert_eq!(repeated.concrete_shape()?, vec![3]);
        // snippet-end:linear_algebra_6
        Ok(())
    }

    snippet_linear_algebra_7()?;

    // snippet source: docs/guides/linear-algebra.md:265
    fn snippet_linear_algebra_7() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_7
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, Qr, QrGauge, QrOptions};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(
    vec![4, 3],
    vec![
        1.0_f64, 4.0, 7.0, 2.0,
        2.0, 5.0, 8.0, 3.0,
        3.0, 6.0, 10.0, 5.0,
    ],
)?;
let mut engine = CpuEngine::serial();
let Qr { q, r } = a.qr_with(&QrOptions::default().gauge(QrGauge::PositiveDiagonal), &mut engine)?;

let identity = Tensor::from_vec_col_major(
    vec![3, 3],
    vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
)?;
let reconstructed = q.matmul(&r, &mut engine)?;
let qt = q.transpose(&[1, 0], &mut engine)?;
let qtq = qt.matmul(&q, &mut engine)?;

assert_eq!(q.shape(), &[4, 3]);
assert_eq!(r.shape(), &[3, 3]);
assert_eq!(identity.shape(), &[3, 3]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
assert!(max_abs_diff(&qtq, &identity)? < 1.0e-12);
        // snippet-end:linear_algebra_7
        Ok(())
    }

    snippet_incremental_householder_qr()?;

    fn snippet_incremental_householder_qr() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:incremental_householder_qr
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{QrGauge, QrOptions, LinalgOps};
use tenferro_runtime::{Tensor, CoreOps};

let initial = Tensor::from_vec_col_major(
    vec![3, 2],
    vec![1.0_f64, 2.0, 0.5, -1.0, 0.2, 2.0],
)?;
let block = Tensor::from_vec_col_major(vec![3, 1], vec![0.5_f64, 1.0, -2.0])?;
let accumulated = Tensor::from_vec_col_major(
    vec![3, 3],
    vec![1.0_f64, 2.0, 0.5, -1.0, 0.2, 2.0, 0.5, 1.0, -2.0],
)?;
let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
let mut engine = CpuEngine::serial();
let state = initial
    .householder_qr(&mut engine)?
    .append_columns(&block, &mut engine)?;
let q = state.q_columns(0..3, options, &mut engine)?;
let r = state.r(options, &mut engine)?;
let reconstructed = q.matmul(&r, &mut engine)?;

assert_eq!(q.shape(), &[3, 3]);
assert_eq!(r.shape(), &[3, 3]);
let error = reconstructed
    .as_slice::<f64>()?
    .iter()
    .zip(accumulated.as_slice::<f64>()?)
    .map(|(actual, expected)| (actual - expected).abs())
    .fold(0.0_f64, f64::max);
assert!(error < 1.0e-12);
        // snippet-end:incremental_householder_qr
        Ok(())
    }

    snippet_linear_algebra_8()?;

    // snippet source: docs/guides/linear-algebra.md:312
    fn snippet_linear_algebra_8() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_8
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{Eigh, LinalgOps};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 1.0, 2.0])?;
let mut engine = CpuEngine::serial();
let Eigh { values, vectors } = a.eigh(&mut engine)?;

assert_eq!(values.shape(), &[2]);
assert_eq!(vectors.shape(), &[2, 2]);

let value_slice = values.as_slice::<f64>()?;
let diagonal = Tensor::from_vec_col_major(
    vec![2, 2],
    vec![value_slice[0], 0.0, 0.0, value_slice[1]],
)?;
let vd = vectors.matmul(&diagonal, &mut engine)?;
let vt = vectors.transpose(&[1, 0], &mut engine)?;
let reconstructed = vd.matmul(&vt, &mut engine)?;

assert_eq!(a.shape(), &[2, 2]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
        // snippet-end:linear_algebra_8
        Ok(())
    }

    snippet_linear_algebra_9()?;

    // snippet source: docs/guides/linear-algebra.md:347
    fn snippet_linear_algebra_9() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_9
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
use tenferro_linalg::TracedLinalgOps;
let trace = TraceContext::new();

let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 0.0, 0.0, 9.0])?;
let factor = a.cholesky()?;

let mut compiler = GraphCompiler::new();
let program = compiler.compile(&[&factor], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder
    .register_engine(runtime_engine_registration(&engine)?)?;
builder
    .install_extension_module(
        tenferro_linalg::extension_module::<CpuEngine>(runtime_engine_id()?)?,
    )?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;

assert_eq!(result.shape(), &[2, 2]);
assert_eq!(result.as_slice::<f64>()?, &[2.0, 0.0, 0.0, 3.0]);
        // snippet-end:linear_algebra_9
        Ok(())
    }

    snippet_linear_algebra_10()?;

    // snippet source: docs/guides/linear-algebra.md:377
    fn snippet_linear_algebra_10() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_10
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
use tenferro_linalg::TracedLinalgOps;
let trace = TraceContext::new();

let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 0.0, 0.0, 9.0])?;
let b = trace.from_vec_col_major(vec![2, 1], vec![8.0_f64, 27.0])?;
let x = a.solve(&b)?;

let mut compiler = GraphCompiler::new();
let program = compiler.compile(&[&x], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder
    .register_engine(runtime_engine_registration(&engine)?)?;
builder
    .install_extension_module(
        tenferro_linalg::extension_module::<CpuEngine>(runtime_engine_id()?)?,
    )?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;

assert_eq!(result.shape(), &[2, 1]);
assert_eq!(result.as_slice::<f64>()?, &[2.0, 3.0]);
        // snippet-end:linear_algebra_10
        Ok(())
    }

    snippet_linear_algebra_11()?;

    // snippet source: docs/guides/linear-algebra.md:415
    fn snippet_linear_algebra_11() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:linear_algebra_11
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{FullPivLu, LinalgOps};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> Result<f64, tenferro_tensor::Error> {
    let lhs = lhs.as_slice::<f64>()?;
    let rhs = rhs.as_slice::<f64>()?;
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max))
}
let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(
    vec![4, 4],
    vec![
        0.0_f64, 4.0, 7.0, 1.0,
        2.0, 5.0, 8.0, 0.0,
        3.0, 6.0, 10.0, 2.0,
        1.0, 2.0, 3.0, 4.0,
    ],
)?;
let b = Tensor::from_vec_col_major(vec![4, 1], vec![1.0_f64, 2.0, 3.0, 4.0])?;

let FullPivLu { p, l, u, q, parity } = a.full_piv_lu(&mut engine)?;
let pt = p.transpose(&[1, 0], &mut engine)?;
let pt_l = pt.matmul(&l, &mut engine)?;
let pt_lu = pt_l.matmul(&u, &mut engine)?;
let reconstructed = pt_lu.matmul(&q, &mut engine)?;
let x = a.full_piv_lu_solve(&b, &mut engine)?;

assert_eq!(p.shape(), &[4, 4]);
assert_eq!(a.shape(), &[4, 4]);
assert!(max_abs_diff(&reconstructed, &a)? < 1.0e-12);
assert_eq!(parity.shape(), &[] as &[usize]);
let parity_value = parity
    .as_slice::<f64>()?
    .first()
    .copied()
    .ok_or_else(|| tenferro_tensor::Error::Internal("missing LU parity value".to_owned()))?;
assert!(parity_value == 1.0 || parity_value == -1.0);
assert_eq!(x.shape(), &[4, 1]);
        // snippet-end:linear_algebra_11
        Ok(())
    }

    snippet_autodiff_18()?;

    // snippet source: docs/guides/autodiff.md:77
    fn snippet_autodiff_18() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:autodiff_18
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::TracedLinalgOps;
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
let trace = TraceContext::new();

let x = trace.from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
let loss = (&x * &x)?.reduce_sum(Some(&[0]))?;
let ad = AdContext::builder().build()?;
let grad = ad.grad(&loss, &x)?;

let mut compiler = GraphCompiler::new();
let program = compiler.compile(&[&grad], &[])?;
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;

assert_eq!(result.shape(), &[3]);
assert_eq!(result.as_slice::<f64>()?, &[2.0, 4.0, 6.0]);
        // snippet-end:autodiff_18
        Ok(())
    }

    snippet_autodiff_19()?;

    // snippet source: docs/guides/autodiff.md:104
    fn snippet_autodiff_19() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:autodiff_19
use tenferro_ad::AdContext;
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
use tenferro_linalg::TracedLinalgOps;
let trace = TraceContext::new();

let mut compiler = GraphCompiler::new();
let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 0.0, 0.0, 9.0])?;
let factor = a.cholesky()?;
let ad = AdContext::builder()
    .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules()?)?
    .build()?;
let loss = factor.reduce_sum(Some(&[0, 1]))?;
let grad_a = ad.grad(&loss, &a)?;
let program = compiler.compile(&[&grad_a], &[])?;

let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;
assert_eq!(result.shape(), &[2, 2]);
        // snippet-end:autodiff_19
        Ok(())
    }

    snippet_autodiff_20()?;

    // snippet source: docs/guides/autodiff.md:139
    fn snippet_autodiff_20() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:autodiff_20
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
let b = trace.from_vec_col_major(
    vec![3, 2],
    vec![0.5_f64, -1.0, 2.0, 1.5, -0.25, 3.0],
)?;
let cotangent = trace.from_vec_col_major(
    vec![2, 2],
    vec![1.0_f64, -0.5, 0.25, 2.0],
)?;

let mut compiler = GraphCompiler::new();
let y = a.matmul(&b)?;
let ad = AdContext::builder().build()?;
let ct_a = ad.vjp(&y, &a, &cotangent)?;
let program = compiler.compile(&[&ct_a], &[])?;

let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;
assert_eq!(result.shape(), &[2, 3]);
// For y = A * B, the cotangent with respect to A is cotangent * B^T.
assert_eq!(
    result.as_slice::<f64>()?,
    &[0.875, 2.75, -1.0625, 0.0, 2.75, 5.0],
);
        // snippet-end:autodiff_20
        Ok(())
    }

    snippet_autodiff_21()?;

    // snippet source: docs/guides/autodiff.md:180
    fn snippet_autodiff_21() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:autodiff_21
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
let b = trace.from_vec_col_major(
    vec![3, 2],
    vec![0.5_f64, -1.0, 2.0, 1.5, -0.25, 3.0],
)?;
let tangent = trace.from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, -0.5, 0.25, 0.0, 2.0, -1.0],
)?;

let mut compiler = GraphCompiler::new();
let y = a.matmul(&b)?;
let ad = AdContext::builder().build()?;
let dy = ad.jvp(&y, &a, &tangent)?;
let program = compiler.compile(&[&dy], &[])?;

let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
let result = outputs.remove(0).into_tensor(&mut engine)?;
assert_eq!(result.shape(), &[2, 2]);
// For y = A * B, the directional derivative with respect to A is dA * B.
assert_eq!(
    result.as_slice::<f64>()?,
    &[4.25, -2.25, 7.4375, -3.75],
);
        // snippet-end:autodiff_21
        Ok(())
    }

    Ok(())
}
