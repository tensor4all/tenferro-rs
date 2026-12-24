//! Array API `keepdims` reductions and shape helpers (#3295) on the concrete,
//! traced and eager layers.

use crate::support::{cpu_runtime, RunTraced};
use num_complex::Complex64;
use tenferro_ad::{EagerRuntime, EagerSession, EagerTensor, TracedTensorAdExt};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    CoreOps, ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor,
};
use tenferro_tensor::{DType, Tensor};

type TR<T> = Result<T, Box<dyn std::error::Error>>;

fn traced(
    input: Tensor,
    op: impl FnOnce(&TracedTensor) -> tenferro_runtime::Result<TracedTensor>,
) -> TR<Tensor> {
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(input.shape().to_vec(), input.as_slice::<f64>()?.to_vec())?;
    let y = op(&x)?;
    let program = GraphCompiler::new().compile(&[&y], &[])?;
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
    let runtime = builder.build()?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let results = {
        let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
        runtime.run(&mut engines, &prepared, &[])?
    };
    let out = results.into_iter().next().ok_or("no output")?;
    Ok(out.into_tensor(&mut engine)?)
}

fn eager(
    input: Tensor,
    op: impl FnOnce(&mut EagerSession<'_>, &EagerTensor) -> tenferro_ad::Result<EagerTensor>,
) -> TR<Tensor> {
    let ctx = EagerRuntime::new()?;
    Ok(ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let x = s.constant_from_host(input)?;
        let y = op(s, &x)?;
        s.duplicate_value(&y)
    })?)
}

/// Run one op on all three layers and require `want` from each.
macro_rules! assert_value {
    ($ty:ty, $input:expr, $shape:expr, $want:expr, $name:ident $(, $arg:expr)*) => {{
        let mut e = CpuEngine::serial();
        let shape: &[usize] = &$shape;
        let want: &[$ty] = &$want;
        for (layer, got) in [
            ("concrete", $input.$name($($arg,)* &mut e)?),
            ("traced", traced($input, |x| x.$name($($arg),*))?),
            ("eager", eager($input, |s, x| s.$name(x $(, $arg)*))?),
        ] {
            assert_eq!(got.shape(), shape, "{layer} {}", stringify!($name));
            assert_eq!(got.as_slice::<$ty>()?, want, "{layer} {}", stringify!($name));
        }
    }};
}

fn matrix() -> Tensor {
    Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()
}

#[test]
fn keepdims_reductions_keep_the_rank() -> TR<()> {
    assert_value!(
        f64,
        matrix(),
        [1, 3],
        [3.0, 7.0, 11.0],
        reduce_sum_keepdims,
        Some(&[0])
    );
    assert_value!(
        f64,
        matrix(),
        [2, 1],
        [3.0, 4.0],
        reduce_mean_keepdims,
        Some(&[-1])
    );
    assert_value!(f64, matrix(), [1, 1], [6.0], reduce_max_keepdims, None);
    assert_value!(
        f64,
        matrix(),
        [1, 3],
        [1.0, 3.0, 5.0],
        reduce_min_keepdims,
        Some(&[0])
    );
    assert_value!(
        f64,
        matrix(),
        [1, 1],
        [720.0],
        reduce_prod_keepdims,
        Some(&[1, 0])
    );
    Ok(())
}

#[test]
fn shape_helpers_keep_column_major_values() -> TR<()> {
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_value!(f64, matrix(), [1, 2, 3, 1], values, expand_dims, &[0, -1]);
    let padded = || Tensor::from_vec_col_major(vec![1, 6, 1], values.to_vec()).unwrap();
    assert_value!(f64, padded(), [6], values, squeeze, &[0, 2]);
    let transposed = [1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
    assert_value!(f64, matrix(), [3, 2], transposed, moveaxis, &[0], &[-1]);
    let mut e = CpuEngine::serial();
    assert!(matrix().squeeze(&[0], &mut e).is_err());
    assert!(matrix().moveaxis(&[0], &[0, 1], &mut e).is_err());
    Ok(())
}

fn tensor(shape: &[usize], values: &[f64]) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), values.to_vec()).unwrap()
}

/// Require `op` to be rejected on all three layers.
macro_rules! assert_rejected {
    ($input:expr, $name:ident $(, $arg:expr)*) => {{
        let mut e = CpuEngine::serial();
        assert!($input.$name($($arg,)* &mut e).is_err(), "concrete {}", stringify!($name));
        assert!(
            traced($input, |x| x.$name($($arg),*)).is_err(),
            "traced {}",
            stringify!($name)
        );
        assert!(
            eager($input, |s, x| s.$name(x $(, $arg)*)).is_err(),
            "eager {}",
            stringify!($name)
        );
    }};
}

#[test]
fn invalid_axes_are_rejected_on_every_layer() {
    for axes in [[2_isize, 0], [-3, 0], [1, -1], [0, 0]] {
        assert_rejected!(matrix(), reduce_sum_keepdims, Some(&axes));
        assert_rejected!(matrix(), reduce_mean_keepdims, Some(&axes));
        assert_rejected!(matrix(), reduce_max_keepdims, Some(&axes));
        assert_rejected!(matrix(), reduce_min_keepdims, Some(&axes));
        assert_rejected!(matrix(), reduce_prod_keepdims, Some(&axes));
        assert_rejected!(matrix(), moveaxis, &axes, &[0, 1]);
        assert_rejected!(matrix(), moveaxis, &[0, 1], &axes);
    }
    assert_rejected!(matrix(), expand_dims, &[3]);
    assert_rejected!(matrix(), expand_dims, &[-4]);
    assert_rejected!(matrix(), expand_dims, &[0, -4]);
    assert_rejected!(matrix(), squeeze, &[2]);
    assert_rejected!(matrix(), squeeze, &[-3]);
    let unit = || tensor(&[1, 2], &[1.0, 2.0]);
    assert_rejected!(unit(), squeeze, &[0, -2]);
    assert_rejected!(unit(), squeeze, &[1]);
}

#[test]
fn rank_zero_inputs() -> TR<()> {
    let scalar = || tensor(&[], &[3.0]);
    assert_value!(f64, scalar(), [], [3.0], reduce_sum_keepdims, None);
    assert_value!(f64, scalar(), [], [3.0], reduce_mean_keepdims, None);
    assert_value!(f64, scalar(), [], [3.0], reduce_max_keepdims, Some(&[]));
    assert_value!(f64, scalar(), [], [3.0], reduce_min_keepdims, None);
    assert_value!(f64, scalar(), [], [3.0], reduce_prod_keepdims, None);
    assert_value!(f64, scalar(), [1], [3.0], expand_dims, &[-1]);
    assert_value!(f64, scalar(), [], [3.0], squeeze, &[]);
    assert_value!(f64, scalar(), [], [3.0], moveaxis, &[], &[]);
    assert_rejected!(scalar(), reduce_sum_keepdims, Some(&[0]));
    assert_rejected!(scalar(), squeeze, &[0]);
    Ok(())
}

#[test]
fn empty_extents() -> TR<()> {
    let empty = || tensor(&[0, 2], &[]);
    assert_value!(
        f64,
        empty(),
        [1, 2],
        [0.0, 0.0],
        reduce_sum_keepdims,
        Some(&[0])
    );
    assert_value!(
        f64,
        empty(),
        [1, 2],
        [1.0, 1.0],
        reduce_prod_keepdims,
        Some(&[-2])
    );
    assert_value!(f64, empty(), [0, 1], [], reduce_mean_keepdims, Some(&[1]));
    assert_value!(f64, empty(), [0, 1, 2], [], expand_dims, &[1]);
    assert_value!(f64, empty(), [2, 0], [], moveaxis, &[0], &[-1]);
    let unit = || tensor(&[0, 1], &[]);
    assert_value!(f64, unit(), [0], [], squeeze, &[-1]);
    // As for `reduce_max` / `reduce_min`, an empty extremum is rejected.
    assert_rejected!(empty(), reduce_max_keepdims, Some(&[0]));
    assert_rejected!(empty(), reduce_min_keepdims, Some(&[0]));
    assert!(symbolic(&empty(), |x| x.reduce_max_keepdims(Some(&[0]))).is_err());
    assert!(symbolic(&empty(), |x| x.reduce_min_keepdims(Some(&[0]))).is_err());
    let mut e = CpuEngine::serial();
    // The mean of nothing is NaN.
    let mean = empty().reduce_mean_keepdims(Some(&[0]), &mut e)?;
    assert!(mean.as_slice::<f64>()?.iter().all(|v| v.is_nan()));
    Ok(())
}

/// Trace `op` once over a symbolic-shape input and run it on `input`.
fn symbolic(
    input: &Tensor,
    op: impl FnOnce(&TracedTensor) -> tenferro_runtime::Result<TracedTensor>,
) -> TR<Tensor> {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, input.shape().len())?;
    Ok(op(&x)?.run_with_inputs_auto(&cpu_runtime(), &[(&x, input)])?)
}

#[track_caller]
fn assert_tensor(got: Tensor, shape: &[usize], want: &[f64]) {
    assert_eq!(got.shape(), shape);
    assert_eq!(got.as_slice::<f64>().unwrap(), want);
}

#[test]
fn traced_ops_accept_symbolic_shapes() -> TR<()> {
    let m = matrix();
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let got = symbolic(&m, |x| x.reduce_sum_keepdims(Some(&[0])))?;
    assert_tensor(got, &[1, 3], &[3.0, 7.0, 11.0]);
    let got = symbolic(&m, |x| x.reduce_mean_keepdims(Some(&[-1])))?;
    assert_tensor(got, &[2, 1], &[3.0, 4.0]);
    let got = symbolic(&m, |x| x.reduce_mean_keepdims(None))?;
    assert_tensor(got, &[1, 1], &[3.5]);
    let got = symbolic(&m, |x| x.reduce_mean_keepdims(Some(&[])))?;
    assert_tensor(got, &[2, 3], &values);
    let got = symbolic(&m, |x| x.reduce_max_keepdims(Some(&[1])))?;
    assert_tensor(got, &[2, 1], &[5.0, 6.0]);
    let got = symbolic(&m, |x| x.reduce_min_keepdims(Some(&[0])))?;
    assert_tensor(got, &[1, 3], &[1.0, 3.0, 5.0]);
    let got = symbolic(&m, |x| x.reduce_prod_keepdims(None))?;
    assert_tensor(got, &[1, 1], &[720.0]);
    let got = symbolic(&m, |x| x.expand_dims(&[1, -1]))?;
    assert_tensor(got, &[2, 1, 3, 1], &values);
    let got = symbolic(&m, |x| x.moveaxis(&[-1], &[0]))?;
    assert_tensor(got, &[3, 2], &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    // An axis inserted by `expand_dims` is known to be 1 and can be squeezed.
    let got = symbolic(&m, |x| x.expand_dims(&[0])?.squeeze(&[0]))?;
    assert_tensor(got, &[2, 3], &values);
    // An empty reduced extent is only known at run time.
    let empty = tensor(&[0, 2], &[]);
    let got = symbolic(&empty, |x| x.reduce_mean_keepdims(Some(&[0])))?;
    assert_eq!(got.shape(), &[1, 2]);
    assert!(got.as_slice::<f64>()?.iter().all(|v| v.is_nan()));
    Ok(())
}

#[test]
fn traced_symbolic_shape_errors_are_reported_while_tracing() -> TR<()> {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 2)?;
    assert!(x.squeeze(&[0]).is_err());
    assert!(x.expand_dims(&[3]).is_err());
    assert!(x.moveaxis(&[0], &[0, 1]).is_err());
    assert!(x.reduce_mean_keepdims(Some(&[0, -2])).is_err());
    // A kept axis keeps its symbolic extent.
    let kept = x.reduce_sum_keepdims(Some(&[0]))?;
    assert_eq!(kept.axis_sym_dim(0)?.constant_value(), Some(1));
    assert_eq!(kept.axis_sym_dim(1)?.constant_value(), None);
    let integers = trace.input_symbolic_shape(DType::I64, 1)?;
    assert!(integers.reduce_mean_keepdims(None).is_err());
    Ok(())
}

/// Require the gradient of `sum(op(x))` at `matrix()`, eagerly and on a traced
/// symbolic-shape graph.
macro_rules! assert_gradient {
    ($want:expr, $name:ident $(, $arg:expr)*) => {{
        let want: [f64; 6] = $want;
        let ctx = EagerRuntime::new()?;
        let x = ctx.variable_from(matrix())?;
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = s.$name(&x $(, $arg)*)?;
            let total = s.reduce_sum(&y, None)?;
            s.backward(&total)?;
            Ok::<_, tenferro_ad::Error>(())
        })?;
        let eager_grad = x.grad()?.ok_or("no gradient")?;

        let trace = TraceContext::new();
        let input = trace.input_symbolic_shape(DType::F64, 2)?;
        let loss = input.$name($($arg),*)?.reduce_sum(None)?;
        let traced_grad = loss
            .grad(&input)?
            .run_with_inputs_auto(&cpu_runtime(), &[(&input, &matrix())])?;

        for (layer, got) in [("eager", eager_grad.as_slice::<f64>()?),
                             ("traced", traced_grad.as_slice::<f64>()?)] {
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-12, "{layer} {}: {got:?}", stringify!($name));
            }
        }
    }};
}

#[test]
fn gradients_follow_the_composed_operations() -> TR<()> {
    let ones = [1.0; 6];
    let third = [1.0 / 3.0; 6];
    assert_gradient!(ones, reduce_sum_keepdims, Some(&[0]));
    assert_gradient!(third, reduce_mean_keepdims, Some(&[-1]));
    assert_gradient!(
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        reduce_max_keepdims,
        Some(&[1])
    );
    assert_gradient!(
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        reduce_min_keepdims,
        Some(&[1])
    );
    // Each entry of a column of length 2 gets the other entry.
    assert_gradient!(
        [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
        reduce_prod_keepdims,
        Some(&[0])
    );
    assert_gradient!(ones, expand_dims, &[0]);
    assert_gradient!(ones, squeeze, &[]);
    assert_gradient!(ones, moveaxis, &[0], &[1]);
    Ok(())
}

/// The mean of nothing is `NaN + 0i` for complex input on every layer,
/// including a symbolic-shape graph, where the count is only known at run time.
#[test]
fn empty_complex_mean_has_a_zero_imaginary_part() -> TR<()> {
    let empty = || Tensor::from_vec_col_major(vec![0, 2], Vec::<Complex64>::new()).unwrap();
    let mut e = CpuEngine::serial();
    let concrete = empty().reduce_mean_keepdims(Some(&[0]), &mut e)?;
    let eager = eager(empty(), |s, x| s.reduce_mean_keepdims(x, Some(&[0])))?;
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::C64, 2)?;
    let symbolic = x
        .reduce_mean_keepdims(Some(&[0]))?
        .run_with_inputs_auto(&cpu_runtime(), &[(&x, &empty())])?;
    for (layer, got) in [
        ("concrete", concrete),
        ("eager", eager),
        ("symbolic", symbolic),
    ] {
        assert_eq!(got.shape(), &[1, 2], "{layer}");
        for value in got.as_slice::<Complex64>()? {
            assert!(value.re.is_nan(), "{layer}: {value}");
            assert_eq!(value.im, 0.0, "{layer}: {value}");
        }
    }
    Ok(())
}

/// The gradient through a `squeeze` that removes a middle axis restores it.
#[test]
fn squeeze_gradient_restores_the_removed_axis() -> TR<()> {
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let weights = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let input = || tensor(&[2, 1, 3], &values);

    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(input())?;
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let y = s.squeeze(&x, &[1])?;
        assert_eq!(y.shape(), &[2, 3]);
        let w = s.constant_from_host(tensor(&[2, 3], &weights))?;
        let weighted = s.mul(&y, &w)?;
        let total = s.reduce_sum(&weighted, None)?;
        s.backward(&total)?;
        Ok::<_, tenferro_ad::Error>(())
    })?;
    let eager_grad = x.grad()?.ok_or("no gradient")?;
    assert_eq!(eager_grad.shape(), &[2, 1, 3]);
    assert_eq!(eager_grad.as_slice::<f64>()?, &weights);

    // `squeeze` needs the removed extent while tracing, so the shape is concrete.
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 1, 3])?;
    let w = trace.from_vec_col_major(vec![2, 3], weights.to_vec())?;
    let y = x.squeeze(&[1])?;
    assert_eq!(y.try_concrete_shape(), Some(vec![2, 3]));
    let traced_grad = y
        .mul(&w)?
        .reduce_sum(None)?
        .grad(&x)?
        .run_with_inputs_auto(&cpu_runtime(), &[(&x, &input())])?;
    assert_tensor(traced_grad, &[2, 1, 3], &weights);
    Ok(())
}
