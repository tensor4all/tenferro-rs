//! Array API `keepdims` reductions and shape helpers (#3295) on the concrete,
//! traced and eager layers.

use tenferro_ad::{EagerRuntime, EagerSession, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    CoreOps, ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor,
};
use tenferro_tensor::Tensor;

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

#[test]
fn eager_gradients_follow_the_composed_operations() -> TR<()> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(matrix())?;
    let loss = ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let moved = s.moveaxis(&x, &[0], &[1])?;
        let expanded = s.expand_dims(&moved, &[0])?;
        let squeezed = s.squeeze(&expanded, &[0])?;
        let mean = s.reduce_mean_keepdims(&squeezed, Some(&[0]))?;
        let total = s.reduce_sum(&mean, None)?;
        s.backward(&total)?;
        Ok::<_, tenferro_ad::Error>(total)
    })?;
    // Sum of the two row means: (1 + 3 + 5) / 3 + (2 + 4 + 6) / 3.
    assert_eq!(loss.value()?.as_slice::<f64>()?, &[7.0]);
    let grad = x.grad()?.ok_or("no gradient")?;
    let third = 1.0 / 3.0;
    let got = grad.as_slice::<f64>()?;
    for g in got {
        assert!((g - third).abs() < 1e-15, "{got:?}");
    }
    Ok(())
}
