//! Executable examples for the bundled `tenferro-compute` downstream skill.

#[rustfmt::skip]
fn concrete_operation_and_column_major() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:concrete-operation
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{TypedTensor, CoreOps};

// Build one pooled engine for the whole computation and pass `&mut engine`
// down; do not construct an engine per call. Size the pool to the cores this
// computation owns (4 here).
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
// The leftmost dimension varies fastest: this is a 2 x 3 column-major tensor.
let x = TypedTensor::<f64>::from_vec_col_major(
    vec![2, 3],
    vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
)?;
let weights = TypedTensor::<f64>::from_vec_col_major(
    vec![3, 2],
    vec![0.5, -1.0, 1.5, 1.0, 2.0, -0.5],
)?;
let projected = x.matmul(&weights, &mut engine)?;
assert_eq!(projected.shape(), &[2, 2]);
assert_eq!(projected.host_data()?, &[3.0, 6.0, 3.5, 11.0]);
    // snippet-end:concrete-operation
    Ok(())
}

#[rustfmt::skip]
fn eager_operation() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:eager-operation
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::{CpuEngine, Pool};

let runtime = EagerRuntime::new()?;
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let x = runtime.variable_from(Tensor::from_vec_col_major(
    vec![3],
    vec![1.0_f64, 2.0, 3.0],
)?)?;
runtime.with_eager_session(&mut engine, |s| {
    let prediction = s.mul(&x, &x)?;
    let loss = s.reduce_sum(&prediction, Some(&[0]))?;
    s.backward(&loss)
})?;
assert_eq!(
    x.grad()?.expect("tracked variable should receive a gradient").as_slice::<f64>()?,
    &[2.0, 4.0, 6.0],
);
    // snippet-end:eager-operation
    Ok(())
}

#[rustfmt::skip]
fn traced_operation_with_extension_registration() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:traced-extension-operation
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine, Pool};
use tenferro_linalg::TracedLinalgOps;
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, Tensor, TraceContext};

let a = Tensor::from_vec_col_major(
    vec![2, 2],
    vec![1.0_f64, 2.0, 3.0, 4.0],
)?;
let trace = TraceContext::new();
let a_in = trace.input_concrete_shape(a.dtype(), &[2, 2])?;
let tenferro_linalg::Svd { s: singular_values, .. } = a_in.svd()?;
let program = GraphCompiler::new().compile(&[&singular_values], &[])?;

let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let mut builder = Runtime::builder();
builder.register_engine(runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(
    runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let reads = [tenferro_runtime::TensorRead::from_tensor(&a)];
let prepared = runtime.prepare(&program, &reads, &[engine.target()])?;
let mut outputs = runtime.run(&mut [&mut engine], &prepared, &reads)?;
let result = outputs.remove(0).into_tensor(&mut engine)?;
assert_eq!(result.shape(), &[2]);
    // snippet-end:traced-extension-operation
    Ok(())
}

#[rustfmt::skip]
fn compile_once_run_many() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:compile-once-run-many
use tenferro_cpu::{runtime_engine_registration, CpuEngine, Pool};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, Tensor, TraceContext};

let trace = TraceContext::new();
let input = trace.input_concrete_shape(tenferro_runtime::DType::F64, &[2])?;
let output = input.abs()?;
// Compile the shape-specialized program once.
let program = GraphCompiler::new().compile(&[&output], &[])?;

// Reuse one engine, runtime and prepared program for repeated inputs:
// `prepare` runs once, `run` replays it.
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let mut builder = Runtime::builder();
builder.register_engine(runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;
let target = engine.target();
let first = Tensor::from_vec_col_major(vec![2], vec![-1.0_f64, 2.0])?;
let prepared = runtime.prepare(
    &program,
    &[tenferro_runtime::TensorRead::from_tensor(&first)],
    &[target],
)?;
for (input, expected) in [
    (vec![-1.0_f64, 2.0], vec![1.0, 2.0]),
    (vec![3.0_f64, -4.0], vec![3.0, 4.0]),
] {
    let value = Tensor::from_vec_col_major(vec![2], input)?;
    let read = tenferro_runtime::TensorRead::from_tensor(&value);
    let outputs = runtime.run(&mut [&mut engine], &prepared, &[read])?;
    let result = outputs.into_iter().next().expect("one output");
    assert_eq!(result.into_tensor(&mut engine)?.as_slice::<f64>()?, &expected);
}
    // snippet-end:compile-once-run-many
    Ok(())
}

#[rustfmt::skip]
fn borrowing_external_memory() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:borrowing-external-memory
use tenferro_runtime::TypedTensorView;
use tenferro_tensor::TypedTensorViewMut;

// Wrap a column-major faer::Mat without copying. faer pads columns to
// alignment, so the borrowed slice spans `col_stride * ncols` elements and the
// column stride is passed explicitly; the padding is never read logically.
let mat = faer::Mat::from_fn(2, 3, |r, c| (r * 3 + c) as f64);
let data = unsafe { std::slice::from_raw_parts(mat.as_ref().as_ptr(), (mat.col_stride() as usize) * mat.ncols()) };
let view = TypedTensorView::from_slice(vec![2, 3], vec![1_isize, mat.col_stride()], 0, data)?;
assert_eq!(view.get(&[1, 2]), Some(&5.0));

// Wrap an ndarray row-major view the same way. Strides are arbitrary, so a
// row-major buffer is not transposed; it is only wrapped.
let arr = ndarray::Array2::from_shape_vec((2, 3), (0..6).map(|i| i as f64).collect())?;
let nview = TypedTensorView::from_slice(arr.shape(), arr.strides(), 0, arr.as_slice().expect("row-major array is contiguous"))?;
assert_eq!(nview.get(&[0, 2]), Some(&2.0));

// The mutable variant writes through the borrowed buffer.
let mut buffer = [0.0_f64, 0.0, 0.0, 0.0];
let mut mview = TypedTensorViewMut::from_slice(vec![2, 2], vec![1, 2], 0, &mut buffer)?;
*mview.get_mut(&[0, 0]).expect("in-bounds index") = 7.0;
assert_eq!(buffer[0], 7.0);
    // snippet-end:borrowing-external-memory
    Ok(())
}

#[rustfmt::skip]
fn engine_reuse() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:engine-reuse
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{CoreOps, TypedTensor};

// One pooled engine for the whole computation; pass `&mut engine` down.
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let swap = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![0.0, 1.0, 1.0, 0.0])?;
let mut state = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
// Many operations through the same `engine`.
for _ in 0..4 {
    state = swap.matmul(&state, &mut engine)?;
}
assert_eq!(state.host_data()?, &[1.0, 2.0, 3.0, 4.0]);
    // snippet-end:engine-reuse
    Ok(())
}

#[rustfmt::skip]
fn conjugated_products() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:conjugated-products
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
// A^H B without building A^H: contract axis 0 of both operands and let the
// kernel conjugate the left one. For A B^H contract axis 1 of both and set
// `.rhs(Conj::Yes)`.
let contract_rows = DotGeneralConfig {
    lhs_contracting_dims: [0].as_slice().into(),
    rhs_contracting_dims: [0].as_slice().into(),
    lhs_batch_dims: [].as_slice().into(),
    rhs_batch_dims: [].as_slice().into(),
};
let ah_b = a.dot_general_with(
    &b,
    contract_rows,
    &DotGeneralOptions::default().lhs(Conj::Yes),
    &mut engine,
)?;
let expected = [C::new(1.0, -5.0), C::new(5.0, 2.0), C::new(1.0, 1.0), C::new(0.0, 3.0)];
assert_eq!(ah_b.host_data()?, &expected);
    // snippet-end:conjugated-products
    Ok(())
}

#[rustfmt::skip]
fn owned_matrix_interop() -> Result<(), Box<dyn std::error::Error>> {
    // snippet-start:owned-matrix-interop
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{CoreOps, TypedTensorView};
use tenferro_tensor::{Dest, TypedTensorViewMut};

// A crate's own column-major matrix type, kept across calls.
struct Mat { rows: usize, cols: usize, data: Vec<f64> }

let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let a = Mat { rows: 2, cols: 2, data: vec![1.0, 2.0, 3.0, 4.0] };
let b = Mat { rows: 2, cols: 2, data: vec![2.0, 0.0, 0.0, 2.0] };
let mut out = Mat { rows: 2, cols: 2, data: vec![0.0; 4] };
for _step in 0..3 {
    // Borrow the inputs instead of `from_vec_col_major(.., data.clone())`.
    let a_view = TypedTensorView::from_slice([a.rows, a.cols], [1, a.rows as isize], 0, &a.data)?;
    let b_view = TypedTensorView::from_slice([b.rows, b.cols], [1, b.rows as isize], 0, &b.data)?;
    // Write into the caller's buffer instead of `as_slice()?.to_vec()`.
    let out_view = TypedTensorViewMut::from_slice([out.rows, out.cols], [1, out.rows as isize], 0, &mut out.data)?;
    a_view.mul_into(&b_view, &mut engine, Dest::overwrite(out_view))?;
}
assert_eq!(out.data, [2.0, 0.0, 0.0, 8.0]);
    // snippet-end:owned-matrix-interop
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    engine_reuse()?;
    conjugated_products()?;
    owned_matrix_interop()?;
    concrete_operation_and_column_major()?;
    eager_operation()?;
    traced_operation_with_extension_registration()?;
    compile_once_run_many()?;
    borrowing_external_memory()?;
    Ok(())
}
