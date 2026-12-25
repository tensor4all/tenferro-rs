//! Array API `keepdims` reductions and shape helpers (#3295) on the concrete,
//! traced and eager layers.

use crate::support::{cpu_runtime, RunTraced};
use num_complex::{Complex32, Complex64};
use tenferro_ad::{EagerRuntime, EagerSession, EagerTensor, TracedTensorAdExt};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    CoreOps, ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor,
};
use tenferro_tensor::{
    DType, DynRank, ErasedHostTensor, ErrorKind, Host, Tensor, TypedTensor, ValidationError,
};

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

/// Run `zeros_like` / `ones_like` on concrete, traced (concrete and symbolic),
/// and eager layers for any built-in dtype.
fn check_like_dtype<T>(input: &Tensor, expected_zero: &[T], expected_one: &[T]) -> TR<()>
where
    T: tenferro_tensor::TensorScalar + PartialEq + std::fmt::Debug,
{
    let shape = input.shape();
    let dtype = input.dtype();
    let mut e = CpuEngine::serial();

    // Concrete
    let cz = input.zeros_like(&mut e)?;
    let co = input.ones_like(&mut e)?;
    assert_eq!(cz.shape(), shape);
    assert_eq!(cz.dtype(), dtype);
    assert_eq!(cz.as_slice::<T>()?, expected_zero);
    assert_eq!(co.shape(), shape);
    assert_eq!(co.dtype(), dtype);
    assert_eq!(co.as_slice::<T>()?, expected_one);

    // Traced (both concrete and symbolic shapes)
    for symbolic in [false, true] {
        let trace = TraceContext::new();
        let tx = if symbolic {
            trace.input_symbolic_shape(dtype, shape.len())?
        } else {
            trace.input_concrete_shape(dtype, shape)?
        };
        let tz = tx.zeros_like()?;
        let to = tx.ones_like()?;
        assert_eq!(tz.rank(), shape.len());
        assert_eq!(to.rank(), shape.len());
        if symbolic {
            for axis in 0..shape.len() {
                assert_eq!(tz.axis_sym_dim(axis as isize)?.constant_value(), None);
                assert_eq!(to.axis_sym_dim(axis as isize)?.constant_value(), None);
            }
        } else {
            assert_eq!(tz.try_concrete_shape(), Some(shape.to_vec()));
            assert_eq!(to.try_concrete_shape(), Some(shape.to_vec()));
        }
        let gz = tz.run_with_inputs_auto(&cpu_runtime(), &[(&tx, input)])?;
        let go = to.run_with_inputs_auto(&cpu_runtime(), &[(&tx, input)])?;
        assert_eq!(gz.shape(), shape);
        assert_eq!(gz.dtype(), dtype);
        assert_eq!(gz.as_slice::<T>()?, expected_zero);
        assert_eq!(go.shape(), shape);
        assert_eq!(go.dtype(), dtype);
        assert_eq!(go.as_slice::<T>()?, expected_one);
    }

    // Eager
    let ez = eager(input.duplicate()?, |s, x| s.zeros_like(x))?;
    let eo = eager(input.duplicate()?, |s, x| s.ones_like(x))?;
    assert_eq!(ez.shape(), shape);
    assert_eq!(ez.dtype(), dtype);
    assert_eq!(ez.as_slice::<T>()?, expected_zero);
    assert_eq!(eo.shape(), shape);
    assert_eq!(eo.dtype(), dtype);
    assert_eq!(eo.as_slice::<T>()?, expected_one);

    Ok(())
}

#[test]
fn zeros_like_and_ones_like_cover_all_builtin_dtypes() -> TR<()> {
    // Include NaN/non-trivial entries to confirm input elements are never read.
    check_like_dtype::<f32>(
        &Tensor::from_vec_col_major(vec![2, 2], vec![f32::NAN, -3.5, 4.0, f32::INFINITY])?,
        &[0.0; 4],
        &[1.0; 4],
    )?;
    check_like_dtype::<f64>(
        &Tensor::from_vec_col_major(vec![2, 3], vec![f64::NAN, 2.0, -3.0, 4.0, 5.0, 6.0])?,
        &[0.0; 6],
        &[1.0; 6],
    )?;
    check_like_dtype::<Complex32>(
        &Tensor::from_vec_col_major(
            vec![2],
            vec![Complex32::new(1.0, -2.0), Complex32::new(f32::NAN, 3.0)],
        )?,
        &[Complex32::new(0.0, 0.0); 2],
        &[Complex32::new(1.0, 0.0); 2],
    )?;
    check_like_dtype::<Complex64>(
        &Tensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(1.0, -2.0), Complex64::new(3.0, 4.0)],
        )?,
        &[Complex64::new(0.0, 0.0); 2],
        &[Complex64::new(1.0, 0.0); 2],
    )?;
    check_like_dtype::<i32>(
        &Tensor::from_vec_col_major(vec![3], vec![-7_i32, 0, 42])?,
        &[0_i32; 3],
        &[1_i32; 3],
    )?;
    check_like_dtype::<i64>(
        &Tensor::from_vec_col_major(vec![2, 2], vec![-1_i64, 2, 3, 4])?,
        &[0_i64; 4],
        &[1_i64; 4],
    )?;
    check_like_dtype::<bool>(
        &Tensor::from_vec_col_major(vec![3], vec![true, false, true])?,
        &[false; 3],
        &[true; 3],
    )?;

    // TypedTensor and strided view on CoreOps
    let mut e = CpuEngine::serial();
    let typed = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0; 6])?;
    let view = typed.as_view().transpose_view([1, 0])?;
    let tz = view.zeros_like(&mut e)?;
    let to = view.ones_like(&mut e)?;
    assert_eq!(tz.shape(), &[3, 2]);
    assert_eq!(tz.host_data()?, &[0.0; 6]);
    assert_eq!(to.shape(), &[3, 2]);
    assert_eq!(to.host_data()?, &[1.0; 6]);
    Ok(())
}

#[test]
fn zeros_like_and_ones_like_handle_rank_zero_and_empty_extents() -> TR<()> {
    // Rank 0
    check_like_dtype::<f64>(&tensor(&[], &[9.0]), &[0.0], &[1.0])?;
    check_like_dtype::<bool>(
        &Tensor::from_vec_col_major(vec![], vec![true])?,
        &[false],
        &[true],
    )?;
    // Empty extents
    check_like_dtype::<f64>(&tensor(&[0], &[]), &[], &[])?;
    check_like_dtype::<f64>(&tensor(&[0, 2], &[]), &[], &[])?;
    check_like_dtype::<i64>(&Tensor::from_vec_col_major(vec![2, 0], vec![])?, &[], &[])?;
    check_like_dtype::<bool>(&Tensor::from_vec_col_major(vec![0, 3], vec![])?, &[], &[])?;
    Ok(())
}

#[test]
fn zeros_like_and_ones_like_reject_external_scalars_and_foreign_runtime() -> TR<()> {
    let payload = ErasedHostTensor::new(
        TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0_f64, 2.0])?,
    );
    let ext_dtype = DType::External(payload.element_type_id());
    let ext_tensor = Tensor::external(payload);

    let check_invalid_arg = |err: &tenferro_tensor::Error| {
        assert_eq!(err.kind(), ErrorKind::Validation, "unexpected error: {err}");
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::InvalidArgument { .. },
                    ..
                }
            ),
            "expected InvalidArgument, got {err:?}"
        );
    };

    // Concrete
    let mut e = CpuEngine::serial();
    check_invalid_arg(&ext_tensor.zeros_like(&mut e).unwrap_err());
    check_invalid_arg(&ext_tensor.ones_like(&mut e).unwrap_err());

    // Traced (both concrete and symbolic)
    let trace = TraceContext::new();
    for tx in [
        trace.input_concrete_shape(ext_dtype, &[2])?,
        trace.input_symbolic_shape(ext_dtype, 2)?,
    ] {
        for err in [tx.zeros_like().unwrap_err(), tx.ones_like().unwrap_err()] {
            match err {
                tenferro_runtime::Error::TensorRuntime(te) => check_invalid_arg(&te),
                other => panic!("expected TensorRuntime InvalidArgument, got {other:?}"),
            }
        }
    }

    // Eager: external scalar rejected with InvalidArgument
    let ctx = EagerRuntime::new()?;
    let e_ext = ctx.constant_from(ext_tensor)?;
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        for err in [
            s.zeros_like(&e_ext).unwrap_err(),
            s.ones_like(&e_ext).unwrap_err(),
        ] {
            match err {
                tenferro_ad::Error::TensorRuntime(te) => check_invalid_arg(&te),
                other => panic!("expected TensorRuntime InvalidArgument, got {other:?}"),
            }
        }
        Ok::<_, tenferro_ad::Error>(())
    })?;

    // Eager: foreign runtime rejected with ContextMismatch
    let other_ctx = EagerRuntime::new()?;
    let foreign = other_ctx.constant_from(matrix())?;
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        assert!(matches!(
            s.zeros_like(&foreign).unwrap_err(),
            tenferro_ad::Error::ContextMismatch { .. }
        ));
        assert!(matches!(
            s.ones_like(&foreign).unwrap_err(),
            tenferro_ad::Error::ContextMismatch { .. }
        ));
        Ok::<_, tenferro_ad::Error>(())
    })?;
    Ok(())
}

#[test]
fn zeros_like_and_ones_like_are_non_differentiable_constants() -> TR<()> {
    // Eager: untracked output; no gradient flows to input through zeros_like / ones_like.
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(matrix())?;
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let z = s.zeros_like(&x)?;
        let o = s.ones_like(&x)?;
        assert!(!z.tracks_grad());
        assert!(!o.tracks_grad());
        let sum_o = s.reduce_sum(&o, None)?;
        assert!(s.grad_optional(&sum_o, &x)?.is_none());
        let combined = s.add(&s.mul(&x, &o)?, &z)?;
        let loss = s.reduce_sum(&combined, None)?;
        s.backward(&loss)?;
        Ok::<_, tenferro_ad::Error>(())
    })?;
    let eager_grad = x
        .grad()?
        .ok_or("expected gradient through x * ones_like(x)")?;
    assert_eq!(eager_grad.as_slice::<f64>()?, &[1.0; 6]);

    // Traced (concrete and symbolic shapes): no gradient flows through the shape reference.
    for symbolic in [false, true] {
        let trace = TraceContext::new();
        let tx = if symbolic {
            trace.input_symbolic_shape(DType::F64, 2)?
        } else {
            trace.input_concrete_shape(DType::F64, &[2, 3])?
        };
        let tz = tx.zeros_like()?;
        let to = tx.ones_like()?;
        // Pure constant output: zero gradient wrt tx
        let zero_grad = to
            .reduce_sum(None)?
            .grad(&tx)?
            .run_with_inputs_auto(&cpu_runtime(), &[(&tx, &matrix())])?;
        assert_tensor(zero_grad, &[2, 3], &[0.0; 6]);
        // Combined with tx: gradient comes only from the direct tx term
        let combined_grad = tx
            .mul(&to)?
            .add(&tz)?
            .reduce_sum(None)?
            .grad(&tx)?
            .run_with_inputs_auto(&cpu_runtime(), &[(&tx, &matrix())])?;
        assert_tensor(combined_grad, &[2, 3], &[1.0; 6]);
        // JVP of ones_like / zeros_like wrt tx is zero
        let tan = trace.from_vec_col_major(vec![2, 3], vec![2.0_f64; 6])?;
        let jvp_o = to
            .jvp(&tx, &tan)?
            .run_with_inputs_auto(&cpu_runtime(), &[(&tx, &matrix())])?;
        assert_tensor(jvp_o, &[2, 3], &[0.0; 6]);
    }
    Ok(())
}
