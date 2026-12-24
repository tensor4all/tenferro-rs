//! Array API predicates, truth reductions, `keepdims`, scalar clamp and shape
//! helpers (#3295) on the concrete, traced and eager layers.

use num_complex::Complex64;
use tenferro_ad::{EagerRuntime, EagerSession, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    CoreOps, ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor,
};
use tenferro_tensor::{DType, ErrorKind, Tensor};

type TR<T> = Result<T, Box<dyn std::error::Error>>;

fn traced(
    input: Tensor,
    op: impl FnOnce(&TracedTensor) -> tenferro_runtime::Result<TracedTensor>,
) -> TR<Tensor> {
    let trace = TraceContext::new();
    let x =
        match input.dtype() {
            DType::F64 => trace
                .from_vec_col_major(input.shape().to_vec(), input.as_slice::<f64>()?.to_vec())?,
            DType::I32 => trace
                .from_vec_col_major(input.shape().to_vec(), input.as_slice::<i32>()?.to_vec())?,
            DType::C64 => trace.from_vec_col_major(
                input.shape().to_vec(),
                input.as_slice::<Complex64>()?.to_vec(),
            )?,
            DType::Bool => trace
                .from_vec_col_major(input.shape().to_vec(), input.as_slice::<bool>()?.to_vec())?,
            other => return Err(format!("unexpected dtype {other:?}").into()),
        };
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

/// Run one unary `bool`-valued op on all three layers and require `want` from each.
macro_rules! assert_bool {
    ($input:expr, $shape:expr, $want:expr, $name:ident $(, $arg:expr)*) => {{
        let mut e = CpuEngine::serial();
        let shape: &[usize] = &$shape;
        let want: &[bool] = &$want;
        for (layer, got) in [
            ("concrete", $input.$name($($arg,)* &mut e)?),
            ("traced", traced($input, |x| x.$name($($arg),*))?),
            ("eager", eager($input, |s, x| s.$name(x $(, $arg)*))?),
        ] {
            assert_eq!(got.shape(), shape, "{layer} {}", stringify!($name));
            assert_eq!(got.as_slice::<bool>()?, want, "{layer} {}", stringify!($name));
        }
    }};
}

/// As `assert_bool!`, for a value-typed result.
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

fn reals() -> Tensor {
    Tensor::from_vec_col_major(
        vec![5],
        vec![1.0_f64, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0],
    )
    .unwrap()
}

#[test]
fn predicates_on_real_values() -> TR<()> {
    assert_bool!(reals(), [5], [false, true, false, false, false], isnan);
    assert_bool!(reals(), [5], [true, false, false, false, true], isfinite);
    assert_bool!(reals(), [5], [false, false, true, true, false], isinf);
    Ok(())
}

#[test]
fn predicates_on_complex_components() -> TR<()> {
    let input = || {
        Tensor::from_vec_col_major(
            vec![5],
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(f64::NAN, f64::INFINITY),
                Complex64::new(f64::NEG_INFINITY, 0.0),
                // Finite components whose magnitude overflows.
                Complex64::new(1.5e308, 1.5e308),
                Complex64::new(0.0, f64::NAN),
            ],
        )
        .unwrap()
    };
    assert_bool!(input(), [5], [false, true, false, false, true], isnan);
    assert_bool!(input(), [5], [true, false, false, true, false], isfinite);
    assert_bool!(input(), [5], [false, true, true, false, false], isinf);
    Ok(())
}

#[test]
fn predicates_on_integers() -> TR<()> {
    let input = || Tensor::from_vec_col_major(vec![3], vec![0_i32, i32::MIN, i32::MAX]).unwrap();
    assert_bool!(input(), [3], [false; 3], isnan);
    assert_bool!(input(), [3], [true; 3], isfinite);
    assert_bool!(input(), [3], [false; 3], isinf);
    Ok(())
}

#[test]
fn predicates_reject_bool() -> TR<()> {
    let flags = Tensor::from_vec_col_major(vec![1], vec![true])?;
    let mut e = CpuEngine::serial();
    for result in [
        flags.isnan(&mut e),
        flags.isfinite(&mut e),
        flags.isinf(&mut e),
    ] {
        assert_eq!(result.expect_err("bool").kind(), ErrorKind::Unsupported);
    }
    Ok(())
}

#[test]
fn all_and_any_reduce_bool() -> TR<()> {
    // Columns: [true, true], [false, true], [false, false].
    let input = || {
        Tensor::from_vec_col_major(vec![2, 3], vec![true, true, false, true, false, false]).unwrap()
    };
    assert_bool!(input(), [3], [true, false, false], all, Some(&[0]));
    assert_bool!(input(), [3], [true, true, false], any, Some(&[0]));
    assert_bool!(input(), [2], [false, false], all, Some(&[-1]));
    assert_bool!(input(), [2], [true, true], any, Some(&[-1]));
    assert_bool!(input(), [], [false], all, None);
    assert_bool!(input(), [], [true], any, None);
    let same = [true, true, false, true, false, false];
    assert_bool!(input(), [2, 3], same, all, Some(&[]));
    assert_bool!(input(), [2, 3], same, any, Some(&[]));
    Ok(())
}

#[test]
fn all_and_any_over_no_elements() -> TR<()> {
    let empty = || Tensor::from_vec_col_major(vec![0, 2], Vec::<bool>::new()).unwrap();
    assert_bool!(empty(), [2], [true, true], all, Some(&[0]));
    assert_bool!(empty(), [2], [false, false], any, Some(&[0]));
    assert_bool!(empty(), [], [true], all, None);
    assert_bool!(empty(), [], [false], any, None);
    Ok(())
}

#[test]
fn all_and_any_refuse_numbers_and_bad_axes() -> TR<()> {
    let mut e = CpuEngine::serial();
    let numbers = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 0.0])?;
    assert_eq!(
        numbers.all(None, &mut e).expect_err("f64").kind(),
        ErrorKind::Unsupported
    );
    let flags = Tensor::from_vec_col_major(vec![2], vec![true, false])?;
    assert!(flags.any(Some(&[1]), &mut e).is_err());
    assert!(flags.any(Some(&[0, -1]), &mut e).is_err());
    assert!(traced(flags.duplicate()?, |x| x.all(Some(&[0, 0]))).is_err());
    assert!(eager(flags, |s, x| s.all(x, Some(&[2]))).is_err());
    Ok(())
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
fn clamp_scalar_bounds_every_element() -> TR<()> {
    assert_value!(
        f64,
        matrix(),
        [2, 3],
        [2.0, 2.0, 3.0, 4.0, 5.0, 5.0],
        clamp_scalar,
        2.0,
        5.0
    );
    let mut e = CpuEngine::serial();
    let complex = Tensor::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 1.0)])?;
    let ints = Tensor::from_vec_col_major(vec![1], vec![4_i32])?;
    for input in [complex, ints] {
        let err = input
            .clamp_scalar(0.0, 1.0, &mut e)
            .expect_err("not a real float");
        assert_eq!(err.kind(), ErrorKind::Unsupported);
    }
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

#[test]
fn eager_gradients_follow_the_composed_operations() -> TR<()> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(matrix())?;
    let loss = ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        // clamp passes 3, 4 through; the max of each row then keeps its column.
        let clamped = s.clamp_scalar(&x, 2.5, 4.5)?;
        let moved = s.moveaxis(&clamped, &[0], &[1])?;
        let expanded = s.expand_dims(&moved, &[0])?;
        let squeezed = s.squeeze(&expanded, &[0])?;
        let mean = s.reduce_mean_keepdims(&squeezed, Some(&[0]))?;
        let total = s.reduce_sum(&mean, None)?;
        s.backward(&total)?;
        Ok::<_, tenferro_ad::Error>(total)
    })?;
    // Means over the three columns of each row: (2.5 + 3 + 4.5) / 3 + (2.5 + 4 + 4.5) / 3.
    assert_eq!(loss.value()?.as_slice::<f64>()?, &[7.0]);
    let grad = x.grad()?.ok_or("no gradient")?;
    let third = 1.0 / 3.0;
    let got = grad.as_slice::<f64>()?;
    let want = [0.0, 0.0, third, third, 0.0, 0.0];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-15, "{got:?}");
    }
    Ok(())
}
