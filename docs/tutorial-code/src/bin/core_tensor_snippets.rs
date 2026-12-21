//! Compiled documentation snippets for issue #1609.

// INVARIANT: Independent documentation examples intentionally leave some imports,
// variables, and helper mains unused when compiled as one family binary.
#![allow(dead_code, unused_imports, unused_variables, unused_mut)]

#[rustfmt::skip]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    snippet_eager_operations_1()?;

    // snippet source: docs/guides/eager-operations.md:48
    fn snippet_eager_operations_1() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_1
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{TraceContext, Tensor, TypedTensor};

let mut engine = CpuEngine::serial();
        // snippet-end:eager_operations_1
        Ok(())
    }

    snippet_eager_operations_mixing()?;

    // snippet source: docs/guides/eager-operations.md (Mixing eager and concrete work)
    fn snippet_eager_operations_mixing() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_mixing
use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let runtime = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = runtime.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, -2.0])?)?;

// Canonical entry: eager ops on a borrowed `EagerSession`.
let y = runtime.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;
let values = runtime.with_eager_session(&mut engine, |s| s.duplicate_value(&y))?;

// AD-free work in the same session: the eager session lends its engine.
let total = runtime.with_eager_session(&mut engine, |s| {
    values
        .reduce_sum(None, s.engine())
        .map_err(tenferro_ad::Error::from)
})?;
assert_eq!(total.as_slice::<f64>()?, &[5.0]);

// The same engine carries concrete work outside an eager session.
let doubled = values.scale_real(2.0, &mut engine)?;
assert_eq!(doubled.as_slice::<f64>()?, &[2.0, 8.0]);

// Nested entry is not needed and not offered: the engine is already borrowed,
// so hold the outer session and issue every operation inside it.
let both = runtime.with_eager_session(&mut engine, |s| {
    let negated = s.neg(&x)?;
    let summed = s.reduce_sum(&negated, None)?;
    Ok::<_, tenferro_ad::Error>((negated, summed))
})?;
assert_eq!(both.0.value()?.as_slice::<f64>()?, &[-1.0, 2.0]);
        // snippet-end:eager_operations_mixing
        Ok(())
    }

    snippet_eager_operations_2()?;

    // snippet source: docs/guides/eager-operations.md:97
    fn snippet_eager_operations_2() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_2
use tenferro_runtime::{Tensor, TypedTensor};
use tenferro_tensor::Rank;

// Dynamic dtype (`Tensor`)
let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;

// Static dtype (`TypedTensor`)
let b = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
let ranked: TypedTensor<f64, Rank<2>> = match b.try_into_rank::<2>() {
    Ok(ranked) => ranked,
    Err(err) => panic!("unexpected rank mismatch: {err}"),
};
assert_eq!(ranked.shape(), &[2, 3]);
let b_bad = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
assert!(b_bad.try_into_rank::<3>().is_err());

// Convert between layers for a specific dtype.
let b_for_tensor = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
let c = Tensor::from_typed(b_for_tensor);
assert_eq!(c.shape(), &[2, 3]);
        // snippet-end:eager_operations_2
        Ok(())
    }

    snippet_eager_operations_3()?;

    // snippet source: docs/guides/eager-operations.md:131
    fn snippet_eager_operations_3() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_3
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{TensorStructural, TypedTensor};

let tensor = TypedTensor::<f64>::from_vec_col_major(
    vec![2, 3],
    vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
).unwrap();
let view = tensor.as_view().transpose_view([1, 0]).unwrap();
let read = view.into_tensor_read().unwrap();
let mut engine = CpuEngine::serial();
let compact = engine.to_contiguous_read(read).unwrap();

assert_eq!(compact.shape(), &[3, 2]);
assert_eq!(compact.as_slice::<f64>().unwrap(), &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        // snippet-end:eager_operations_3
        Ok(())
    }

    snippet_eager_operations_4()?;

    // snippet source: docs/guides/eager-operations.md:154
    fn snippet_eager_operations_4() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_4
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
let b = Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0])?;

let sum = a.add(&b, &mut engine)?;
let product = a.mul(&b, &mut engine)?;
let negated = a.neg(&mut engine)?;

assert_eq!(sum.as_slice::<f64>().unwrap(), &[5.0, 7.0, 9.0]);
assert_eq!(product.as_slice::<f64>().unwrap(), &[4.0, 10.0, 18.0]);
assert_eq!(negated.as_slice::<f64>().unwrap(), &[-1.0, -2.0, -3.0]);
        // snippet-end:eager_operations_4
        Ok(())
    }

    snippet_eager_operations_5()?;

    // snippet source: docs/guides/eager-operations.md:173
    fn snippet_eager_operations_5() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_5
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_runtime::Tensor;

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![3, 3], vec![
    2.0_f64, 1.0, 0.0,
    1.0, 3.0, 1.0,
    0.0, 1.0, 2.0,
])?;
let b = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
let svd = a.svd(&mut engine)?;
let qr = a.qr(&mut engine)?;
let chol = a.cholesky(&mut engine)?;
let eigh = a.eigh(&mut engine)?;
let x = a.solve(&b, &mut engine)?;
assert_eq!(svd.s.shape(), &[3]);
assert_eq!(qr.q.shape(), &[3, 3]);
assert_eq!(chol.shape(), &[3, 3]);
assert_eq!(eigh.values.shape(), &[3]);
assert_eq!(eigh.vectors.shape(), &[3, 3]);
assert_eq!(x.shape(), &[3]);
        // snippet-end:eager_operations_5
        Ok(())
    }

    snippet_eager_operations_6()?;

    // snippet source: docs/guides/eager-operations.md:214
    fn snippet_eager_operations_6() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_6
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;

// Transpose / Reshape / Reduce on one borrowed engine.
let at = a.transpose(&[1, 0], &mut engine)?;
let flat = a.reshape(&[6], &mut engine)?;
let col_sum = a.reduce_sum(Some(&[0]), &mut engine)?;
assert_eq!(at.shape(), &[3, 2]);
assert_eq!(flat.shape(), &[6]);
assert_eq!(col_sum.shape(), &[3]);
        // snippet-end:eager_operations_6
        Ok(())
    }

    snippet_eager_operations_7()?;

    // snippet source: docs/guides/eager-operations.md:245
    fn snippet_eager_operations_7() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_7
use tenferro_runtime::Tensor;

let t = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
let data: &[f64] = t.as_slice::<f64>().unwrap();
assert_eq!(data, &[1.0, 2.0, 3.0]);
        // snippet-end:eager_operations_7
        Ok(())
    }

    snippet_eager_operations_8()?;

    // snippet source: docs/guides/eager-operations.md:282
    fn snippet_eager_operations_8() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_8
use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap()).unwrap();
let y = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap()).unwrap();

// Each forward pass borrows the engine for its own eager session.
let loss = ctx.with_eager_session(&mut engine, |s| {
    let product = s.mul(&x, &y)?;
    s.reduce_sum(&product, Some(&[0]))
})?;
ctx.with_eager_session(&mut engine, |s| s.backward(&loss))?;
assert_eq!(x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(), &[3.0, 4.0]);

let loss = ctx.with_eager_session(&mut engine, |s| {
    let product = s.mul(&x, &y)?;
    s.reduce_sum(&product, Some(&[0]))
})?;
ctx.with_eager_session(&mut engine, |s| s.backward(&loss))?;
assert_eq!(x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(), &[6.0, 8.0]);

x.clear_grad().unwrap();
assert!(x.grad().unwrap().is_none());

let loss = ctx.with_eager_session(&mut engine, |s| {
    let product = s.mul(&x, &y)?;
    s.reduce_sum(&product, Some(&[0]))
})?;
ctx.with_eager_session(&mut engine, |s| s.backward(&loss))?;
assert_eq!(x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(), &[3.0, 4.0]);

ctx.clear_grads().unwrap();
assert!(x.grad().unwrap().is_none());
assert!(y.grad().unwrap().is_none());
Ok(())
}
        // snippet-end:eager_operations_8
        Ok(())
    }

    snippet_eager_operations_9()?;

    // snippet source: docs/guides/eager-operations.md:316
    fn snippet_eager_operations_9() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_9
use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap()).unwrap();
let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap()).unwrap();

let y = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;
ctx.with_eager_session(&mut engine, |s| s.backward_with(&y, &seed)).unwrap();
assert_eq!(x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(), &[4.0, 12.0]);
Ok(())
}
        // snippet-end:eager_operations_9
        Ok(())
    }

    snippet_eager_operations_10()?;

    // snippet source: docs/guides/eager-operations.md:340
    fn snippet_eager_operations_10() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_10
use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap()).unwrap();
let y = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;
let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap()).unwrap();
let tangent = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap()).unwrap();

let vjp = ctx.with_eager_session(&mut engine, |s| s.vjp(&y, &x, &seed)).unwrap();
let jvp = ctx.with_eager_session(&mut engine, |s| s.jvp(&y, &x, &tangent)).unwrap();
let vjp_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&vjp)).unwrap();
assert_eq!(vjp_tensor.as_slice::<f64>().unwrap(), &[4.0, 6.0]);
let jvp_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&jvp)).unwrap();
assert_eq!(jvp_tensor.as_slice::<f64>().unwrap(), &[4.0, 6.0]);
assert!(x.grad().unwrap().is_none());
Ok(())
}
        // snippet-end:eager_operations_10
        Ok(())
    }

    snippet_eager_operations_11()?;

    // snippet source: docs/guides/eager-operations.md:372
    fn snippet_eager_operations_11() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_11
use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64]).unwrap()).unwrap();
let tangent = ctx.constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap()).unwrap();

let loss = ctx.with_eager_session(&mut engine, |s| {
    let square = s.mul(&x, &x)?;
    s.mul(&square, &x)
})?;
let grad = ctx.with_eager_session(&mut engine, |s| s.grad(&loss, &x)).unwrap();
let hvp = ctx.with_eager_session(&mut engine, |s| s.jvp(&grad, &x, &tangent)).unwrap();

let grad_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&grad)).unwrap();
assert_eq!(grad_tensor.as_slice::<f64>().unwrap(), &[27.0]);
let hvp_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&hvp)).unwrap();
assert_eq!(hvp_tensor.as_slice::<f64>().unwrap(), &[18.0]);
Ok(())
}
        // snippet-end:eager_operations_11
        Ok(())
    }

    snippet_eager_operations_12()?;

    // snippet source: docs/guides/eager-operations.md:400
    fn snippet_eager_operations_12() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_12
use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64]).unwrap()).unwrap();
let y = ctx.with_eager_session(&mut engine, |s| {
    let _guard = ctx.no_grad();
    s.mul(&x, &x)
})?;
assert!(!y.tracks_grad());
Ok(())
}
        // snippet-end:eager_operations_12
        Ok(())
    }

    snippet_eager_operations_13()?;

    // snippet source: docs/guides/eager-operations.md:421
    fn snippet_eager_operations_13() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:eager_operations_13
use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let a = ctx.variable_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap()).unwrap();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 6.0]).unwrap()).unwrap();

let y = ctx.with_eager_session(&mut engine, |session| session.matmul(&a, &x))?;
let y_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&y)).unwrap();
assert_eq!(y_tensor.as_slice::<f64>().unwrap(), &[23.0, 34.0]);

let loss = ctx.with_eager_session(&mut engine, |s| {
    let squared = s.mul(&y, &y)?;
    s.reduce_sum(&squared, Some(&[0, 1]))
})?;
let loss_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&loss)).unwrap();
assert_eq!(loss_tensor.as_slice::<f64>().unwrap(), &[1685.0]);

ctx.with_eager_session(&mut engine, |s| s.backward(&loss)).unwrap();
assert_eq!(x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(), &[182.0, 410.0]);
Ok(())
}
        // snippet-end:eager_operations_13
        Ok(())
    }

    snippet_tensor_operations_14()?;

    // snippet source: docs/guides/tensor-operations.md:74
    fn snippet_tensor_operations_14() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_14
use tenferro_tensor::{Rank, TypedTensor};

let mut x = TypedTensor::<f64>::from_vec_col_major(
    vec![2, 2],
    vec![1.0, 2.0, 3.0, 4.0],
)
.unwrap();
assert_eq!(x.shape(), &[2, 2]);
assert_eq!(*x.get(&[1, 0]).unwrap(), 2.0);

*x.get_mut(&[0, 1]).unwrap() = 5.0;
assert_eq!(*x.get(&[1, 1]).unwrap(), 4.0);

let sum: f64 = x.host_data().unwrap().iter().copied().sum();
assert_eq!(sum, 12.0);

let static_rank = TypedTensor::<f64, Rank<2>>::from_vec_col_major(
    [2, 2],
    vec![1.0, 2.0, 3.0, 4.0],
)
.unwrap();
assert_eq!(static_rank.rank(), 2);
        // snippet-end:tensor_operations_14
        Ok(())
    }

    snippet_tensor_operations_15()?;

    // snippet source: docs/guides/tensor-operations.md:110
    fn snippet_tensor_operations_15() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_15
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    CompareDir, TypedTensor, CoreOps};

let mut engine = CpuEngine::serial();
let x = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
let y = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![4.0, 5.0, 6.0]).unwrap();

let sum = x.add(&y, &mut engine).unwrap();
let product = x.mul(&y, &mut engine).unwrap();
let total = product.reduce_sum(Some(&[0]), &mut engine).unwrap();
let mask = sum.compare(&product, CompareDir::Lt, &mut engine).unwrap();
let selected = mask
    .where_select(&sum, &product, &mut engine)
    .unwrap();

assert_eq!(sum.as_slice().unwrap(), &[5.0, 7.0, 9.0]);
assert_eq!(product.as_slice().unwrap(), &[4.0, 10.0, 18.0]);
assert_eq!(total.as_slice().unwrap(), &[32.0]);
assert_eq!(mask.as_slice().unwrap(), &[false, true, true]);
assert_eq!(selected.as_slice().unwrap(), &[4.0, 7.0, 9.0]);
        // snippet-end:tensor_operations_15
        Ok(())
    }

    snippet_tensor_operations_16()?;

    // snippet source: docs/guides/tensor-operations.md:154
    fn snippet_tensor_operations_16() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_16
use tenferro_tensor::TypedTensor;

let mut x = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
for value in x.host_data_mut().unwrap() {
    *value *= 2.0;
}
assert_eq!(x.as_slice().unwrap(), &[2.0, 4.0, 6.0]);
        // snippet-end:tensor_operations_16
        Ok(())
    }

    snippet_tensor_operations_17()?;

    // snippet source: docs/guides/tensor-operations.md:207
    fn snippet_tensor_operations_17() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_17
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
let b = Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0])?;

let sum = a.add(&b, &mut engine).unwrap();
let product = a.mul(&b, &mut engine).unwrap();

assert_eq!(sum.as_slice::<f64>().unwrap(), &[5.0, 7.0, 9.0]);
assert_eq!(product.as_slice::<f64>().unwrap(), &[4.0, 10.0, 18.0]);
        // snippet-end:tensor_operations_17
        Ok(())
    }

    snippet_tensor_operations_18()?;

    // snippet source: docs/guides/tensor-operations.md:228
    fn snippet_tensor_operations_18() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_18
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap()).unwrap();
let y = ctx.with_eager_session(&mut engine, |s| {
    let squared = s.mul(&x, &x)?;
    s.reduce_sum(&squared, Some(&[0]))
})?;

ctx.with_eager_session(&mut engine, |s| s.backward(&y)).unwrap();
assert_eq!(x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(), &[2.0, 4.0, 6.0]);
Ok(())
}
        // snippet-end:tensor_operations_18
        Ok(())
    }

    snippet_tensor_operations_19()?;

    // snippet source: docs/guides/tensor-operations.md:246
    fn snippet_tensor_operations_19() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_19
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap();
let b = trace.from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap();
let sum = (&a + &b).unwrap();
let product = (&a * &b).unwrap();

let mut compiler = GraphCompiler::new();
let program = compiler.compile(&[&sum, &product], &[]).unwrap();
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder
    .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
    .unwrap();
let runtime = builder.build().unwrap();
let prepared = runtime.prepare(&program, &[], &[engine.target()]).unwrap();
let outputs = runtime.run(&mut [&mut engine], &prepared, &[]).unwrap();
let outputs: Vec<_> = outputs
    .into_iter()
    .map(|output| output.into_tensor(&mut engine).unwrap())
    .collect();

assert_eq!(outputs[0].as_slice::<f64>().unwrap(), &[5.0, 7.0, 9.0]);
assert_eq!(outputs[1].as_slice::<f64>().unwrap(), &[4.0, 10.0, 18.0]);
        // snippet-end:tensor_operations_19
        Ok(())
    }

    snippet_tensor_operations_20()?;

    // snippet source: docs/guides/tensor-operations.md:277
    fn snippet_tensor_operations_20() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_20
use tenferro_runtime::{Error, TracedTensor};

fn add_three(
    a: &TracedTensor,
    b: &TracedTensor,
    c: &TracedTensor,
) -> Result<TracedTensor, Error> {
    let ab = (a + b)?;
    let sum = (&ab + c)?;
    let canonical = a.add(b)?.add(c)?;
    let _ = canonical;
    Ok(sum)
}
        // snippet-end:tensor_operations_20
        Ok(())
    }

    snippet_tensor_operations_21()?;

    // snippet source: docs/guides/tensor-operations.md:299
    fn snippet_tensor_operations_21() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_21
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![0.0_f64, 1.0, 2.0]).unwrap()).unwrap();
let y = ctx.with_eager_session(&mut engine, |session| session.exp(&x))?;

let y_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&y)).unwrap();
let data = y_tensor.as_slice::<f64>().unwrap();

assert!((data[0] - 1.0).abs() < 1e-12);
assert!((data[1] - std::f64::consts::E).abs() < 1e-12);
assert!((data[2] - 7.38905609893065).abs() < 1e-12);
Ok(())
}
        // snippet-end:tensor_operations_21
        Ok(())
    }

    snippet_tensor_operations_22()?;

    // snippet source: docs/guides/tensor-operations.md:318
    fn snippet_tensor_operations_22() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_22
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
let reshaped = a.reshape(&[6], &mut engine).unwrap();
let transposed = a.transpose(&[1, 0], &mut engine).unwrap();

assert_eq!(reshaped.shape(), &[6]);
assert_eq!(reshaped.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
assert_eq!(transposed.shape(), &[3, 2]);
assert_eq!(transposed.as_slice::<f64>().unwrap(), &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        // snippet-end:tensor_operations_22
        Ok(())
    }

    snippet_tensor_operations_23()?;

    // snippet source: docs/guides/tensor-operations.md:338
    fn snippet_tensor_operations_23() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_23
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let v = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap()).unwrap();
let repeated = ctx.with_eager_session(&mut engine, |s| s.broadcast_in_dim(&v, &[3, 2], &[0]))?;

assert_eq!(repeated.shape(), &[3, 2]);
assert_eq!(ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&repeated)).unwrap().as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
Ok(())
}
        // snippet-end:tensor_operations_23
        Ok(())
    }

    snippet_tensor_operations_24()?;

    // snippet source: docs/guides/tensor-operations.md:354
    fn snippet_tensor_operations_24() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_24
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
// Logical matrix:
// [[1.0, 3.0, 5.0],
//  [2.0, 4.0, 6.0]]
let row_sums = a.reduce_sum(Some(&[1]), &mut engine).unwrap();
let total = a.reduce_sum(Some(&[0, 1]), &mut engine).unwrap();

assert_eq!(row_sums.shape(), &[2]);
assert_eq!(row_sums.as_slice::<f64>().unwrap(), &[9.0, 12.0]);
assert_eq!(total.shape(), &[] as &[usize]);
// Rank-0 tensors hold one scalar element; as_slice() returns a length-1 slice.
assert_eq!(total.as_slice::<f64>().unwrap(), &[21.0]);
        // snippet-end:tensor_operations_24
        Ok(())
    }

    snippet_tensor_operations_dot_general_layout()?;

    // snippet source: docs/guides/tensor-operations.md (Contraction Output Layout)
    fn snippet_tensor_operations_dot_general_layout() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:tensor_operations_dot_general_layout
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{DotGeneralConfig, Tensor, CoreOps};

// Attention scores: q[d, lq, b] and k[d, lk, b] (column-major, batch last).
let (d, lq, lk, b) = (2, 3, 4, 2);
let q_data: Vec<f64> = (0..d * lq * b).map(|v| v as f64).collect();
let k_data: Vec<f64> = (0..d * lk * b).map(|v| 0.5 * v as f64).collect();
let q = Tensor::from_vec_col_major(vec![d, lq, b], q_data.clone())?;
let k = Tensor::from_vec_col_major(vec![d, lk, b], k_data.clone())?;
let config = DotGeneralConfig {
    lhs_contracting_dims: [0].as_slice().into(),
    rhs_contracting_dims: [0].as_slice().into(),
    lhs_batch_dims: [2].as_slice().into(),
    rhs_batch_dims: [2].as_slice().into(),
};
let mut engine = CpuEngine::serial();
let scores = q.dot_general(&k, config, &mut engine)?;
// Output is [lhs free..., rhs free..., batch...] = [lq, lk, b].
// Move batch first only if a consumer needs [b, lq, lk].
let batch_leading = scores.transpose(&[2, 0, 1], &mut engine)?;
assert_eq!(scores.shape(), &[lq, lk, b]);
assert_eq!(batch_leading.shape(), &[b, lq, lk]);

// scores[i, j, n] = sum_c q[c, i, n] * k[c, j, n]
let at = |data: &[f64], dims: [usize; 3], idx: [usize; 3]| {
    data[idx[0] + dims[0] * (idx[1] + dims[1] * idx[2])]
};
let s = scores.as_slice::<f64>()?;
for n in 0..b {
    for j in 0..lk {
        for i in 0..lq {
            let expected: f64 = (0..d)
                .map(|c| at(&q_data, [d, lq, b], [c, i, n]) * at(&k_data, [d, lk, b], [c, j, n]))
                .sum();
            assert_eq!(s[i + lq * (j + lk * n)], expected);
        }
    }
}
        // snippet-end:tensor_operations_dot_general_layout
        Ok(())
    }

    snippet_memory_order_25()?;

    // snippet source: docs/guides/memory-order.md:30
    fn snippet_memory_order_25() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:memory_order_25
use tenferro_runtime::Tensor;

let tensor = Tensor::from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0],
)?;

assert_eq!(tensor.shape(), &[2, 3]);
assert_eq!(
    tensor.as_slice::<f64>().unwrap(),
    &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
);
        // snippet-end:memory_order_25
        Ok(())
    }

    snippet_memory_order_26()?;

    // snippet source: docs/guides/memory-order.md:52
    fn snippet_memory_order_26() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:memory_order_26
use tenferro_runtime::Tensor;

let tensor = Tensor::from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0],
)?;

assert_eq!(
    tensor.as_slice::<f64>().unwrap(),
    &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
);
        // snippet-end:memory_order_26
        Ok(())
    }

    snippet_memory_order_27()?;

    // snippet source: docs/guides/memory-order.md:85
    fn snippet_memory_order_27() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:memory_order_27
use tenferro_runtime::Tensor;

let tensor = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 2.0, 4.0])?;
let (shape, data) = tensor.into_vec_col_major::<f64>().unwrap();

assert_eq!(shape, vec![2, 2]);
assert_eq!(data, vec![1.0, 3.0, 2.0, 4.0]);
        // snippet-end:memory_order_27
        Ok(())
    }

    snippet_cpu_execution_28()?;

    // snippet source: docs/guides/cpu-execution.md:23
    fn snippet_cpu_execution_28() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:cpu_execution_28
use tenferro_cpu::{Pool, CpuEngine};

// The caller owns the pool: tenferro builds no threads of its own.
let pool = Pool::builder().threads(4).build()?;
let engine = CpuEngine::new(pool);
println!("workers={}", engine.num_threads());
        // snippet-end:cpu_execution_28
        Ok(())
    }

    snippet_cpu_execution_try_new()?;

    // snippet source: docs/guides/cpu-execution.md (try_new)
    fn snippet_cpu_execution_try_new() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:cpu_execution_try_new
use tenferro_cpu::{CpuEngine, Pool};

// Fail fast instead of falling back to serial execution if the pool's workers
// cannot be reserved within the 10-second retry budget.
let pool = Pool::builder().threads(4).build()?;
let engine = CpuEngine::try_new(pool)?;
assert!(engine.has_team());
assert_eq!(engine.num_threads(), 4);
        // snippet-end:cpu_execution_try_new
        Ok(())
    }

    snippet_cpu_execution_29()?;

    // snippet source: docs/guides/cpu-execution.md:55
    fn snippet_cpu_execution_29() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:cpu_execution_29
use tenferro_cpu::CpuEngine;

// A serial engine has no pool at all: every operation runs on the calling
// thread, so it is safe to use from inside a pool the caller already owns.
let engine = CpuEngine::serial();
assert_eq!(engine.num_threads(), 1);
        // snippet-end:cpu_execution_29
        Ok(())
    }

    snippet_cpu_execution_lanes()?;

    // snippet source: docs/guides/cpu-execution.md (lanes)
    fn snippet_cpu_execution_lanes() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:cpu_execution_lanes
use tenferro_cpu::{linalg_interop::BufferPool, CpuEngine, Pool};
use tenferro_linalg::{LinalgOps, Svd};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::new(Pool::builder().threads(2).build()?);
// One pool per lane, owned by the caller and reused across calls.
let mut pools = [BufferPool::new(), BufferPool::new()];
let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 1.0])?;
let b = Tensor::from_vec_col_major(vec![2, 2], vec![3.0_f64, 0.0, 0.0, 1.0])?;
let results = engine.with_lanes(&[1, 1], &mut pools, |index, lane| {
    let input = if index == 0 { &a } else { &b };
    input.svd(lane)
})?;
for result in results {
    let Svd { s, .. } = result?;
    assert_eq!(s.shape(), &[2]);
}
        // snippet-end:cpu_execution_lanes
        Ok(())
    }

    snippet_cpu_execution_outer_loop()?;

    // snippet source: docs/guides/cpu-execution.md (outer loops)
    fn snippet_cpu_execution_outer_loop() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:cpu_execution_outer_loop
use std::num::NonZeroUsize;
use std::sync::Mutex;
use tenferro_cpu::threadteam::Exec;
use tenferro_cpu::{CpuEngine, CpuPlanCache, Pool};
use tenferro_runtime::{CoreOps, TypedTensor};

// Many small, independent items: the outer loop owns the threads, so keep the
// pool for the loop instead of handing it to an engine.
let pool = Pool::builder().threads(2).build()?;
let items = (0..8)
    .map(|k| TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![k as f64, 0.0, 0.0, 1.0]))
    .collect::<Result<Vec<_>, _>>()?;
let plans = CpuPlanCache::new();
let slots: Vec<Mutex<Option<tenferro_tensor::Result<TypedTensor<f64>>>>> =
    items.iter().map(|_| Mutex::new(None)).collect();
Exec::new(&pool, pool.width().get())?.for_ranges(items.len(), NonZeroUsize::MIN, |range| {
    // One serial engine per task, reused for every item of its range and
    // sharing one plan cache. A serial engine never enters a pool, so the
    // outer loop is not oversubscribed.
    let mut engine = CpuEngine::serial().with_plan_cache(plans.clone());
    for i in range {
        let square = items[i].matmul(&items[i], &mut engine);
        *slots[i].lock().expect("no job panicked") = Some(square);
    }
});
for (k, slot) in slots.into_iter().enumerate() {
    let square = slot.into_inner().expect("no job panicked").ok_or("every item ran")??;
    assert_eq!(square.host_data()?, &[(k * k) as f64, 0.0, 0.0, 1.0]);
}
        // snippet-end:cpu_execution_outer_loop
        Ok(())
    }

    snippet_cpu_execution_30()?;

    // snippet source: docs/guides/cpu-execution.md:160
    fn snippet_cpu_execution_30() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:cpu_execution_30
let engine = tenferro_cpu::CpuEngine::new(
    tenferro_cpu::Pool::builder().threads(2).build()?,
);
println!(
    "workers={} batch_policy={:?}",
    engine.num_threads(),
    engine.batch_policy()
);
        // snippet-end:cpu_execution_30
        Ok(())
    }

    snippet_cpu_execution_plan_cache_release()?;

    // snippet source: docs/guides/cpu-execution.md
    fn snippet_cpu_execution_plan_cache_release() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:cpu_execution_plan_cache_release
let mut engine = tenferro_cpu::CpuEngine::serial();
// ... run one phase of work ...
engine.plan_cache().clear(); // plan tables only
engine.reset_buffer_pool(); // buffers only; plans are untouched
assert_eq!(engine.plan_cache().stats().entries, 0);
        // snippet-end:cpu_execution_plan_cache_release
        Ok(())
    }

    snippet_devices_and_gpu_31()?;

    // snippet source: docs/guides/devices-and-gpu.md:181
    fn snippet_devices_and_gpu_31() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:devices_and_gpu_31
use tenferro_gpu::cuda::{cuda_devices, download_tensor, gpu_available, upload_tensor, CudaEngine};
use tenferro_tensor::Tensor;

if !gpu_available() {
    return Ok(());
}
let devices = cuda_devices()?;
let Some(device) = devices.first() else { return Ok(()); };
let engine = CudaEngine::open(device.id())?;
let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
let gpu_x = upload_tensor(engine.runtime(), &x)?;
let cpu_x = download_tensor(engine.runtime(), &gpu_x)?;
assert_eq!(cpu_x.as_slice::<f64>()?, &[1.0, 2.0]);
        // snippet-end:devices_and_gpu_31
        Ok(())
    }

    // snippet source: docs/guides/devices-and-gpu.md:225
    snippet_views_and_slicing_33()?;

    // snippet source: docs/guides/views-and-slicing.md:13
    fn snippet_views_and_slicing_33() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:views_and_slicing_33
use tenferro_tensor::{Rank, TypedTensor};

let tensor = TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 3], vec![1.0; 6])?;
let view = tensor.as_view();
assert_eq!(view.shape(), &[2, 3]);
assert_eq!(view.strides(), &[1, 2]);
assert_eq!(view.get(&[1, 2]), Some(&1.0));
        // snippet-end:views_and_slicing_33
        Ok(())
    }

    snippet_views_and_slicing_34()?;

    // snippet source: docs/guides/views-and-slicing.md:26
    fn snippet_views_and_slicing_34() -> Result<(), Box<dyn std::error::Error>> {
use tenferro_tensor::{Rank, TypedTensor};
let tensor = TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 3], vec![1.0; 6])?;
let view = tensor.as_view();
        // snippet-start:views_and_slicing_34
let transposed = view.transpose_view([1, 0])?;
let reversed = transposed.slice_view(&[
    tenferro_tensor::StridedSliceSpec::all(),
    tenferro_tensor::StridedSliceSpec::reverse(),
])?;
assert_eq!(reversed.shape(), &[3, 2]);
        // snippet-end:views_and_slicing_34
        Ok(())
    }

    snippet_views_and_slicing_35()?;

    // snippet source: docs/guides/views-and-slicing.md:45
    fn snippet_views_and_slicing_35() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:views_and_slicing_35
use tenferro_tensor::{Rank, TypedTensor};

let mut tensor = TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![0.0; 4])?;
{
    let mut view = tensor.as_view_mut();
    *view.get_mut(&[1, 0]).ok_or("missing element")? = 4.0;
}
assert_eq!(tensor.as_slice()?, &[0.0, 4.0, 0.0, 0.0]);
        // snippet-end:views_and_slicing_35
        Ok(())
    }

    snippet_views_and_slicing_36()?;

    // snippet source: docs/guides/views-and-slicing.md:66
    fn snippet_views_and_slicing_36() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:views_and_slicing_36
use tenferro_tensor::{Rank, TypedTensor};

let tensor = TypedTensor::<f64, Rank<1>>::from_vec_col_major([3], vec![1.0, 2.0, 3.0])?;
let view = tensor.as_view();
let duplicate = view.duplicate()?;
assert_eq!(duplicate.as_slice()?, &[1.0, 2.0, 3.0]);
assert_ne!(view.as_slice()?.as_ptr(), duplicate.as_slice()?.as_ptr());
        // snippet-end:views_and_slicing_36
        Ok(())
    }

    Ok(())
}
