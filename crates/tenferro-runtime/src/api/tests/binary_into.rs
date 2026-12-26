//! Overwrite destination tests for binary, clamp and scalar-scaling core
//! operations (#3356).

use std::collections::HashSet;

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AsView, CompareDir, DType, Dest, DotGeneralConfig, ElementwiseReadOp, Engine, ErrorKind,
    GatherConfig, PadConfig, ScatterConfig, SliceConfig, Tensor, TensorAnalytic, TensorBuffer,
    TensorDeviceTransfer, TensorDot, TensorElementwise, TensorFusion, TensorIndexing, TensorRead,
    TensorReduction, TensorStructural, TensorViewMut, TensorWrite, TypedTensor, TypedTensorViewMut,
    TypedTensorWrite,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

const GUARD: f64 = 99.5;

fn assert_tensor_bits(got: &Tensor, want: &Tensor, context: &str) -> TR<()> {
    assert_eq!(got.shape(), want.shape(), "{context}: shape");
    assert_eq!(got.dtype(), want.dtype(), "{context}: dtype");
    match got.dtype() {
        tenferro_tensor::DType::F32 => {
            for (i, (g, w)) in got
                .as_slice::<f32>()?
                .iter()
                .zip(want.as_slice::<f32>()?)
                .enumerate()
            {
                assert_eq!(g.to_bits(), w.to_bits(), "{context}: f32[{i}] {g} vs {w}");
            }
        }
        tenferro_tensor::DType::F64 => {
            for (i, (g, w)) in got
                .as_slice::<f64>()?
                .iter()
                .zip(want.as_slice::<f64>()?)
                .enumerate()
            {
                assert_eq!(g.to_bits(), w.to_bits(), "{context}: f64[{i}] {g} vs {w}");
            }
        }
        tenferro_tensor::DType::C32 => {
            for (i, (g, w)) in got
                .as_slice::<Complex32>()?
                .iter()
                .zip(want.as_slice::<Complex32>()?)
                .enumerate()
            {
                assert_eq!(
                    (g.re.to_bits(), g.im.to_bits()),
                    (w.re.to_bits(), w.im.to_bits()),
                    "{context}: c32[{i}] {g} vs {w}"
                );
            }
        }
        tenferro_tensor::DType::C64 => {
            for (i, (g, w)) in got
                .as_slice::<Complex64>()?
                .iter()
                .zip(want.as_slice::<Complex64>()?)
                .enumerate()
            {
                assert_eq!(
                    (g.re.to_bits(), g.im.to_bits()),
                    (w.re.to_bits(), w.im.to_bits()),
                    "{context}: c64[{i}] {g} vs {w}"
                );
            }
        }
        tenferro_tensor::DType::I32 => assert_eq!(
            got.as_slice::<i32>()?,
            want.as_slice::<i32>()?,
            "{context}: i32"
        ),
        tenferro_tensor::DType::I64 => assert_eq!(
            got.as_slice::<i64>()?,
            want.as_slice::<i64>()?,
            "{context}: i64"
        ),
        tenferro_tensor::DType::Bool => assert_eq!(
            got.as_slice::<bool>()?,
            want.as_slice::<bool>()?,
            "{context}: bool"
        ),
        other => return Err(format!("unexpected dtype {other:?}").into()),
    }
    Ok(())
}

fn visit_col_major(shape: &[usize], f: &mut impl FnMut(&[usize])) {
    fn rec(shape: &[usize], index: &mut [usize], axis: usize, f: &mut impl FnMut(&[usize])) {
        if axis == usize::MAX {
            f(index);
            return;
        }
        for value in 0..shape[axis] {
            index[axis] = value;
            rec(shape, index, axis.wrapping_sub(1), f);
        }
    }
    if shape.contains(&0) {
        return;
    }
    let mut index = vec![0usize; shape.len()];
    if shape.is_empty() {
        f(&index);
    } else {
        rec(shape, &mut index, shape.len() - 1, f);
    }
}

fn guarded_layout(shape: &[usize]) -> (Vec<isize>, isize, usize) {
    let mut strides = Vec::with_capacity(shape.len());
    let mut next = 2isize;
    for (axis, &dim) in shape.iter().enumerate() {
        strides.push(next);
        if axis == 0 {
            next = next.saturating_mul(dim.max(1) as isize).saturating_add(1);
        } else {
            next = next
                .saturating_add(shape[axis - 1].max(1) as isize * strides[axis - 1])
                .saturating_add(1);
        }
    }
    let offset = 1isize;
    let mut max_offset = offset;
    if !shape.contains(&0) {
        for (&dim, &stride) in shape.iter().zip(&strides) {
            if dim > 0 {
                max_offset = max_offset.saturating_add((dim - 1) as isize * stride);
            }
        }
    }
    (strides, offset, max_offset as usize + 2)
}

fn with_guarded_f64_dest(
    shape: &[usize],
    expected: &Tensor,
    run: impl FnOnce(TensorViewMut<'_>) -> tenferro_tensor::Result<()>,
) -> TR<()> {
    let (strides, offset, len) = guarded_layout(shape);
    let mut storage = vec![GUARD; len];
    let mut logical = Vec::new();
    visit_col_major(shape, &mut |index| {
        let mut physical = offset;
        for (&i, &stride) in index.iter().zip(&strides) {
            physical += i as isize * stride;
        }
        storage[physical as usize] = f64::NAN;
        logical.push(physical as usize);
    });
    {
        let view = TypedTensorViewMut::<f64>::from_slice(shape, strides, offset, &mut storage)?;
        run(TensorViewMut::F64(view))?;
    }
    let want = expected.as_slice::<f64>()?;
    for (k, &physical) in logical.iter().enumerate() {
        assert_eq!(
            storage[physical].to_bits(),
            want[k].to_bits(),
            "destination element {k} differs"
        );
    }
    let logical_set: HashSet<usize> = logical.into_iter().collect();
    for (physical, &value) in storage.iter().enumerate() {
        if !logical_set.contains(&physical) {
            assert_eq!(value, GUARD, "guard element {physical} was modified");
        }
    }
    Ok(())
}

fn with_guarded_c64_dest(
    shape: &[usize],
    expected: &Tensor,
    run: impl FnOnce(TensorViewMut<'_>) -> tenferro_tensor::Result<()>,
) -> TR<()> {
    let (strides, offset, len) = guarded_layout(shape);
    let guard = Complex64::new(GUARD, GUARD);
    let mut storage = vec![guard; len];
    let mut logical = Vec::new();
    visit_col_major(shape, &mut |index| {
        let mut physical = offset;
        for (&i, &stride) in index.iter().zip(&strides) {
            physical += i as isize * stride;
        }
        storage[physical as usize] = Complex64::new(f64::NAN, f64::NAN);
        logical.push(physical as usize);
    });
    {
        let view =
            TypedTensorViewMut::<Complex64>::from_slice(shape, strides, offset, &mut storage)?;
        run(TensorViewMut::C64(view))?;
    }
    let want = expected.as_slice::<Complex64>()?;
    for (k, &physical) in logical.iter().enumerate() {
        let got = storage[physical];
        let want = want[k];
        assert_eq!(
            (got.re.to_bits(), got.im.to_bits()),
            (want.re.to_bits(), want.im.to_bits()),
            "destination element {k} differs"
        );
    }
    let logical_set: HashSet<usize> = logical.into_iter().collect();
    for (physical, &value) in storage.iter().enumerate() {
        if !logical_set.contains(&physical) {
            assert_eq!(value, guard, "guard element {physical} was modified");
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Xlogy,
    Maximum,
    Minimum,
}

const BIN_OPS: [BinOp; 9] = [
    BinOp::Add,
    BinOp::Sub,
    BinOp::Mul,
    BinOp::Div,
    BinOp::Rem,
    BinOp::Pow,
    BinOp::Xlogy,
    BinOp::Maximum,
    BinOp::Minimum,
];

impl BinOp {
    fn name(self) -> &'static str {
        match self {
            BinOp::Add => "add_into",
            BinOp::Sub => "sub_into",
            BinOp::Mul => "mul_into",
            BinOp::Div => "div_into",
            BinOp::Rem => "rem_into",
            BinOp::Pow => "pow_into",
            BinOp::Xlogy => "xlogy_into",
            BinOp::Maximum => "maximum_into",
            BinOp::Minimum => "minimum_into",
        }
    }

    fn alloc(
        self,
        a: &TensorRead<'_>,
        b: &TensorRead<'_>,
        e: &mut CpuEngine,
    ) -> tenferro_tensor::Result<Tensor> {
        match self {
            BinOp::Add => a.add(b, e),
            BinOp::Sub => a.sub(b, e),
            BinOp::Mul => a.mul(b, e),
            BinOp::Div => a.div(b, e),
            BinOp::Rem => a.rem(b, e),
            BinOp::Pow => a.pow(b, e),
            BinOp::Xlogy => a.xlogy(b, e),
            BinOp::Maximum => a.maximum(b, e),
            BinOp::Minimum => a.minimum(b, e),
        }
    }

    fn run_erased(
        self,
        a: &TensorRead<'_>,
        b: &TensorRead<'_>,
        e: &mut CpuEngine,
        dest: Dest<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            BinOp::Add => a.add_into(b, e, dest),
            BinOp::Sub => a.sub_into(b, e, dest),
            BinOp::Mul => a.mul_into(b, e, dest),
            BinOp::Div => a.div_into(b, e, dest),
            BinOp::Rem => a.rem_into(b, e, dest),
            BinOp::Pow => a.pow_into(b, e, dest),
            BinOp::Xlogy => a.xlogy_into(b, e, dest),
            BinOp::Maximum => a.maximum_into(b, e, dest),
            BinOp::Minimum => a.minimum_into(b, e, dest),
        }
    }

    fn run_typed_f64(
        self,
        a: &TypedTensor<f64>,
        b: &TypedTensor<f64>,
        e: &mut CpuEngine,
        dest: Dest<TypedTensorWrite<'_, f64>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            BinOp::Add => a.add_into(b, e, dest),
            BinOp::Sub => a.sub_into(b, e, dest),
            BinOp::Mul => a.mul_into(b, e, dest),
            BinOp::Div => a.div_into(b, e, dest),
            BinOp::Rem => a.rem_into(b, e, dest),
            BinOp::Pow => a.pow_into(b, e, dest),
            BinOp::Xlogy => a.xlogy_into(b, e, dest),
            BinOp::Maximum => a.maximum_into(b, e, dest),
            BinOp::Minimum => a.minimum_into(b, e, dest),
        }
    }
}

fn f64_inputs() -> TR<(TypedTensor<f64>, TypedTensor<f64>)> {
    let a = TypedTensor::<f64>::from_vec_col_major(
        vec![2, 3],
        vec![0.0, -0.0, f64::NAN, 2.0, -3.0, 4.0],
    )?;
    let b = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![0.0, 2.0, -1.0])?;
    Ok((a, b))
}

#[test]
fn binary_into_matches_allocating_with_broadcast_and_zero_stride() -> TR<()> {
    let mut e = CpuEngine::serial();
    let (a_t, b_t) = f64_inputs()?;
    let a = Tensor::from_typed(a_t.duplicate()?);
    let b = Tensor::from_typed(b_t.duplicate()?);
    let a_read = a.as_read();
    let b_read = b.as_read();
    let b_zero = b_read.clone().broadcast_in_dim_view(&[2, 3], &[1])?;

    for op in BIN_OPS {
        let context = op.name();
        let want = op.alloc(&a_read, &b_read, &mut e)?;
        assert_eq!(want.shape(), &[2, 3], "{context}: broadcast shape");

        for poison in [f64::NAN, -0.0, f64::INFINITY] {
            let mut out = Tensor::from_vec_col_major(vec![2, 3], vec![poison; 6])?;
            op.run_erased(&a_read, &b_read, &mut e, Dest::overwrite(&mut out))?;
            assert_tensor_bits(&out, &want, &format!("{context} erased poison {poison}"))?;

            let mut out_t = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![poison; 6])?;
            op.run_typed_f64(&a_t, &b_t, &mut e, Dest::overwrite(&mut out_t))?;
            assert_tensor_bits(
                &Tensor::from_typed(out_t),
                &want,
                &format!("{context} typed poison {poison}"),
            )?;
        }

        // Zero-stride input view, with the broadcast input as receiver.
        let want_zero = op.alloc(&b_zero, &a_read, &mut e)?;
        let mut out = Tensor::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
        op.run_erased(&b_zero, &a_read, &mut e, Dest::overwrite(&mut out))?;
        assert_tensor_bits(&out, &want_zero, &format!("{context} zero-stride input"))?;

        // Non-contiguous, offset destination with guard elements.
        with_guarded_f64_dest(&[2, 3], &want, |view| {
            op.run_erased(&a_read, &b_read, &mut e, Dest::overwrite(view))
        })?;
    }
    Ok(())
}

#[test]
fn clamp_into_matches_allocating_with_unequal_broadcast_ranks() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a_t = TypedTensor::<f64>::from_vec_col_major(
        vec![2, 3],
        vec![-2.0, 0.0, f64::NAN, 2.0, 4.0, -0.0],
    )?;
    let lower_t = TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![-1.0, 1.0])?;
    let upper_t = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![3.0, -0.5, 5.0])?;
    let a = Tensor::from_typed(a_t.duplicate()?);
    let lower = Tensor::from_typed(lower_t.duplicate()?);
    let upper = Tensor::from_typed(upper_t.duplicate()?);
    let want = a.clamp(&lower, &upper, &mut e)?;
    assert_eq!(want.shape(), &[2, 3]);

    let mut out = Tensor::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
    a.clamp_into(&lower, &upper, &mut e, Dest::overwrite(&mut out))?;
    assert_tensor_bits(&out, &want, "clamp_into erased")?;

    let mut out_t = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
    a_t.clamp_into(&lower_t, &upper_t, &mut e, Dest::overwrite(&mut out_t))?;
    assert_tensor_bits(&Tensor::from_typed(out_t), &want, "clamp_into typed")?;

    with_guarded_f64_dest(&[2, 3], &want, |view| {
        a.clamp_into(&lower, &upper, &mut e, Dest::overwrite(view))
    })
}

fn tensor_for_scale(dtype: tenferro_tensor::DType) -> TR<Tensor> {
    use tenferro_tensor::DType;
    match dtype {
        DType::F32 => Ok(Tensor::from_vec_col_major(
            vec![2, 2],
            vec![f32::NAN, -0.0, 0.0, 2.5],
        )?),
        DType::F64 => Ok(Tensor::from_vec_col_major(
            vec![2, 2],
            vec![f64::NAN, -0.0, 0.0, 2.5],
        )?),
        DType::C32 => Ok(Tensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex32::new(f32::NAN, 0.0),
                Complex32::new(-0.0, 0.0),
                Complex32::new(0.5, -1.0),
                Complex32::new(-2.0, 3.0),
            ],
        )?),
        DType::C64 => Ok(Tensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex64::new(f64::NAN, 0.0),
                Complex64::new(-0.0, 0.0),
                Complex64::new(0.5, -1.0),
                Complex64::new(-2.0, 3.0),
            ],
        )?),
        DType::I32 => Ok(Tensor::from_vec_col_major(
            vec![2, 2],
            vec![0_i32, -1, 2, -3],
        )?),
        DType::Bool => Ok(Tensor::from_vec_col_major(
            vec![2, 2],
            vec![true, false, true, false],
        )?),
        other => Err(format!("unsupported scale test dtype {other:?}").into()),
    }
}

#[test]
fn scale_real_and_complex_into_match_allocating_and_use_scalar_hooks() -> TR<()> {
    use tenferro_tensor::DType;
    let mut e = CpuEngine::serial();
    for dtype in [DType::F32, DType::F64, DType::C32, DType::C64, DType::I32] {
        let a = tensor_for_scale(dtype)?;
        for factor in [2.5_f64, -0.0, 0.0] {
            let want = a.scale_real(factor, &mut e)?;
            let len = want.shape().iter().product();
            let mut out = match dtype {
                DType::F32 => {
                    Tensor::from_vec_col_major(want.shape().to_vec(), vec![f32::NAN; len])?
                }
                DType::F64 => {
                    Tensor::from_vec_col_major(want.shape().to_vec(), vec![f64::NAN; len])?
                }
                DType::C32 => Tensor::from_vec_col_major(
                    want.shape().to_vec(),
                    vec![Complex32::new(f32::NAN, f32::NAN); len],
                )?,
                DType::C64 => Tensor::from_vec_col_major(
                    want.shape().to_vec(),
                    vec![Complex64::new(f64::NAN, f64::NAN); len],
                )?,
                DType::I32 => Tensor::from_vec_col_major(want.shape().to_vec(), vec![99_i32; len])?,
                DType::Bool => Tensor::from_vec_col_major(want.shape().to_vec(), vec![true; len])?,
                _ => unreachable!(),
            };
            a.scale_real_into(factor, &mut e, Dest::overwrite(&mut out))?;
            assert_tensor_bits(
                &out,
                &want,
                &format!("scale_real_into {dtype:?} factor {factor}"),
            )?;
        }
    }

    for dtype in [DType::C32, DType::C64] {
        let a = tensor_for_scale(dtype)?;
        let factor = Complex64::new(1.25, -2.5);
        let want = a.scale_complex(factor, &mut e)?;
        let len = want.shape().iter().product();
        let mut out = match dtype {
            DType::C32 => Tensor::from_vec_col_major(
                want.shape().to_vec(),
                vec![Complex32::new(f32::NAN, f32::NAN); len],
            )?,
            _ => Tensor::from_vec_col_major(
                want.shape().to_vec(),
                vec![Complex64::new(f64::NAN, f64::NAN); len],
            )?,
        };
        a.scale_complex_into(factor, &mut e, Dest::overwrite(&mut out))?;
        assert_tensor_bits(&out, &want, &format!("scale_complex_into {dtype:?}"))?;

        // Typed complex destination with a non-real coefficient.
        let typed = TypedTensor::<Complex64>::from_vec_col_major(
            vec![2],
            vec![Complex64::new(1.0, -2.0), Complex64::new(0.5, 0.25)],
        )?;
        let want_typed = typed.scale_complex(factor, &mut e)?;
        let mut out_t = TypedTensor::<Complex64>::from_vec_col_major(
            vec![2],
            vec![Complex64::new(f64::NAN, f64::NAN); 2],
        )?;
        typed.scale_complex_into(factor, &mut e, Dest::overwrite(&mut out_t))?;
        assert_eq!(out_t.host_data()?, want_typed.host_data()?);
    }

    // Bool scaling is unsupported by the allocating route; the overwrite route
    // matches that refusal and leaves its destination untouched.
    let flags = Tensor::from_vec_col_major(vec![2], vec![true, false])?;
    let alloc_err = flags
        .scale_real(1.0, &mut e)
        .expect_err("allocating Bool scale_real");
    let mut out = Tensor::from_vec_col_major(vec![2], vec![true, true])?;
    let into_err = flags
        .scale_real_into(1.0, &mut e, Dest::overwrite(&mut out))
        .expect_err("Bool scale_real_into");
    assert_eq!(into_err.kind(), alloc_err.kind());
    assert_eq!(out.as_slice::<bool>()?, &[true, true]);
    Ok(())
}

#[test]
fn integer_division_error_matches_allocating() -> TR<()> {
    let mut e = CpuEngine::serial();
    let lhs = Tensor::from_vec_col_major(vec![2], vec![7_i32, 9])?;
    let rhs = Tensor::from_vec_col_major(vec![2], vec![1_i32, 0])?;
    let alloc_err = lhs.div(&rhs, &mut e).expect_err("allocating");
    let mut out = Tensor::from_vec_col_major(vec![2], vec![99_i32, 98])?;
    let into_err = lhs
        .div_into(&rhs, &mut e, Dest::overwrite(&mut out))
        .expect_err("div_into");
    assert_eq!(alloc_err.kind(), ErrorKind::NumericalFailure);
    assert_eq!(into_err.kind(), ErrorKind::NumericalFailure);
    Ok(())
}

#[test]
fn invalid_broadcast_coefficient_and_destination_leave_contents_unchanged() -> TR<()> {
    let mut e = CpuEngine::serial();
    let sentinel = vec![7.5_f64; 6];
    let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let good = Tensor::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0])?;
    let bad_broadcast = Tensor::from_vec_col_major(vec![4], vec![1.0, 2.0, 3.0, 4.0])?;

    // Invalid broadcast leaves destination unchanged for every binary entry.
    for op in BIN_OPS {
        let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.clone())?;
        let before = out.as_slice::<f64>()?.to_vec();
        let err = op
            .run_erased(
                &a.as_read(),
                &bad_broadcast.as_read(),
                &mut e,
                Dest::overwrite(&mut out),
            )
            .expect_err(op.name());
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{}: {err}",
            op.name()
        );
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());
    }

    // Invalid broadcast leaves the clamp destination unchanged.
    let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.clone())?;
    let before = out.as_slice::<f64>()?.to_vec();
    let err = a
        .clamp_into(&bad_broadcast, &good, &mut e, Dest::overwrite(&mut out))
        .expect_err("clamp_into bad broadcast");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(out.as_slice::<f64>()?, before.as_slice());

    // Invalid coefficients leave the destination unchanged.
    let ints = Tensor::from_vec_col_major(vec![2], vec![1_i32, 2])?;
    let mut out = Tensor::from_vec_col_major(vec![2], vec![99_i32, 98])?;
    let err = ints
        .scale_real_into(f64::NAN, &mut e, Dest::overwrite(&mut out))
        .expect_err("scale_real i32 NaN");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(out.as_slice::<i32>()?, &[99, 98]);

    let mut out = Tensor::from_vec_col_major(vec![2], vec![99_i32, 98])?;
    let err = ints
        .scale_real_into(1.0e30, &mut e, Dest::overwrite(&mut out))
        .expect_err("scale_real i32 overflow");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(out.as_slice::<i32>()?, &[99, 98]);

    let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.clone())?;
    let before = out.as_slice::<f64>()?.to_vec();
    let err = a
        .scale_complex_into(Complex64::new(1.0, 2.0), &mut e, Dest::overwrite(&mut out))
        .expect_err("scale_complex on f64");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(out.as_slice::<f64>()?, before.as_slice());

    // Invalid destinations and undeclared modes leave contents unchanged for
    // every entry, including clamp and both scaling entries.
    for op in BIN_OPS {
        for label in ["accumulate", "scaled"] {
            let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.clone())?;
            let before = out.as_slice::<f64>()?.to_vec();
            let dest = if label == "accumulate" {
                Dest::accumulate(&mut out)
            } else {
                Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
            };
            let err = op
                .run_erased(&a.as_read(), &good.as_read(), &mut e, dest)
                .expect_err(label);
            assert_eq!(err.kind(), ErrorKind::Unsupported, "{} {label}", op.name());
            assert_eq!(out.as_slice::<f64>()?, before.as_slice());
        }
        let mut out = Tensor::from_vec_col_major(vec![3, 2], sentinel.clone())?;
        let before = out.as_slice::<f64>()?.to_vec();
        let err = op
            .run_erased(
                &a.as_read(),
                &good.as_read(),
                &mut e,
                Dest::overwrite(&mut out),
            )
            .expect_err("wrong shape");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());
    }
    for label in ["accumulate", "scaled"] {
        let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.clone())?;
        let before = out.as_slice::<f64>()?.to_vec();
        let dest = if label == "accumulate" {
            Dest::accumulate(&mut out)
        } else {
            Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
        };
        let err = a.clamp_into(&good, &good, &mut e, dest).expect_err(label);
        assert_eq!(err.kind(), ErrorKind::Unsupported, "clamp {label}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());

        let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.clone())?;
        let before = out.as_slice::<f64>()?.to_vec();
        let dest = if label == "accumulate" {
            Dest::accumulate(&mut out)
        } else {
            Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
        };
        let err = a.scale_real_into(2.0, &mut e, dest).expect_err(label);
        assert_eq!(err.kind(), ErrorKind::Unsupported, "scale_real {label}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());

        let c = tensor_for_scale(DType::C64)?;
        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(7.5, 7.5); 4])?;
        let before = out.as_slice::<Complex64>()?.to_vec();
        let dest = if label == "accumulate" {
            Dest::accumulate(&mut out)
        } else {
            Dest::scaled(&mut out, Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0))
        };
        let err = c
            .scale_complex_into(Complex64::new(1.25, -2.5), &mut e, dest)
            .expect_err(label);
        assert_eq!(err.kind(), ErrorKind::Unsupported, "scale_complex {label}");
        assert_eq!(out.as_slice::<Complex64>()?, before.as_slice());
    }

    // Undeclared modes are rejected before factor conversion or dtype checks.
    let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.clone())?;
    let before = out.as_slice::<f64>()?.to_vec();
    let err = a
        .scale_complex_into(Complex64::new(1.0, 2.0), &mut e, Dest::accumulate(&mut out))
        .expect_err("scale_complex accumulate on f64");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(out.as_slice::<f64>()?, before.as_slice());

    let ints = Tensor::from_vec_col_major(vec![2], vec![1_i32, 2])?;
    let mut out = Tensor::from_vec_col_major(vec![2], vec![99_i32, 98])?;
    let err = ints
        .scale_real_into(f64::NAN, &mut e, Dest::accumulate(&mut out))
        .expect_err("scale_real accumulate with bad factor");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(out.as_slice::<i32>()?, &[99, 98]);

    // Wrong destination shapes leave contents unchanged for both scaling entries.
    let mut out = Tensor::from_vec_col_major(vec![3, 2], sentinel.clone())?;
    let before = out.as_slice::<f64>()?.to_vec();
    let err = a
        .scale_real_into(2.0, &mut e, Dest::overwrite(&mut out))
        .expect_err("scale_real wrong shape");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(out.as_slice::<f64>()?, before.as_slice());

    let c = tensor_for_scale(DType::C64)?;
    let mut out = Tensor::from_vec_col_major(vec![4, 1], vec![Complex64::new(7.5, 7.5); 4])?;
    let before = out.as_slice::<Complex64>()?.to_vec();
    let err = c
        .scale_complex_into(
            Complex64::new(1.25, -2.5),
            &mut e,
            Dest::overwrite(&mut out),
        )
        .expect_err("scale_complex wrong shape");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(out.as_slice::<Complex64>()?, before.as_slice());

    Ok(())
}

#[test]
fn scale_into_handles_guarded_destinations_and_engines_without_scale_hook() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(vec![2, 3], vec![f64::NAN, -0.0, 0.0, 2.5, -3.0, 4.0])?;
    let factor = 2.5;
    let want = a.scale_real(factor, &mut e)?;
    with_guarded_f64_dest(&[2, 3], &want, |view| {
        a.scale_real_into(factor, &mut e, Dest::overwrite(view))
    })?;

    let c = Tensor::from_vec_col_major(
        vec![2, 3],
        vec![
            Complex64::new(f64::NAN, 0.0),
            Complex64::new(-0.0, 0.0),
            Complex64::new(0.5, -1.0),
            Complex64::new(-2.0, 3.0),
            Complex64::new(1.0, 2.0),
            Complex64::new(-0.25, 0.75),
        ],
    )?;
    let cfactor = Complex64::new(1.25, -2.5);
    let want_c = c.scale_complex(cfactor, &mut e)?;
    with_guarded_c64_dest(&[2, 3], &want_c, |view| {
        c.scale_complex_into(cfactor, &mut e, Dest::overwrite(view))
    })?;

    // An engine that does not override `Engine::scale_read_into` still writes
    // float and complex destinations through the same-device fallback.
    let mut engine = NoScaleHookEngine {
        inner: CpuEngine::serial(),
    };
    let mut out = Tensor::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
    a.scale_real_into(factor, &mut engine, Dest::overwrite(&mut out))?;
    assert_tensor_bits(&out, &want, "fallback scale_real_into")?;
    let mut out_c =
        Tensor::from_vec_col_major(vec![2, 3], vec![Complex64::new(f64::NAN, f64::NAN); 6])?;
    c.scale_complex_into(cfactor, &mut engine, Dest::overwrite(&mut out_c))?;
    assert_tensor_bits(&out_c, &want_c, "fallback scale_complex_into")?;
    Ok(())
}

struct NoScaleHookEngine {
    inner: CpuEngine,
}

macro_rules! unused_engine_methods {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)+) => {
        $(
            fn $name(&mut self, $($arg: $ty),*) -> $ret {
                $(let _ = &$arg;)*
                unreachable!(concat!(stringify!($name), " is not used by NoScaleHookEngine"))
            }
        )+
    };
}

impl TensorStructural for NoScaleHookEngine {
    fn copy_read_into(
        &mut self,
        src: TensorRead<'_>,
        dst: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        self.inner.copy_read_into(src, dst)
    }

    unused_engine_methods! {
        fn cast_read(input: TensorRead<'_>, to: DType) -> tenferro_tensor::Result<Tensor>;
        fn extract_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
        fn embed_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
        fn tril_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
        fn triu_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
        fn transpose_read(input: TensorRead<'_>, perm: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reshape_read(input: TensorRead<'_>, shape: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn broadcast_in_dim_read(input: TensorRead<'_>, shape: &[usize], dims: &[usize]) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorElementwise for NoScaleHookEngine {
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        inputs: &[TensorRead<'_>],
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        self.inner.elementwise_read_into(op, inputs, out)
    }

    fn mul_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.mul_read(lhs, rhs)
    }

    unused_engine_methods! {
        fn add_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sub_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn div_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn maximum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn minimum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn neg_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn conj_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn abs_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sign_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn compare_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, dir: &CompareDir) -> tenferro_tensor::Result<Tensor>;
        fn select_read(pred: TensorRead<'_>, on_true: TensorRead<'_>, on_false: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn clamp_read(input: TensorRead<'_>, lower: TensorRead<'_>, upper: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
    }
}

impl tenferro_tensor::TensorRandom for NoScaleHookEngine {}

impl TensorAnalytic for NoScaleHookEngine {
    unused_engine_methods! {
        fn exp_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn log_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sin_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn cos_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn tanh_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sqrt_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn rsqrt_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn pow_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn expm1_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn log1p_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn erf_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn erfc_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn xlogy_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorReduction for NoScaleHookEngine {
    unused_engine_methods! {
        fn reduce_sum_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reduce_prod_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reduce_max_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reduce_min_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorIndexing for NoScaleHookEngine {
    unused_engine_methods! {
        fn gather_read(operand: TensorRead<'_>, start_indices: TensorRead<'_>, config: &GatherConfig) -> tenferro_tensor::Result<Tensor>;
        fn scatter_read(operand: TensorRead<'_>, scatter_indices: TensorRead<'_>, updates: TensorRead<'_>, config: &ScatterConfig) -> tenferro_tensor::Result<Tensor>;
        fn slice_read(input: TensorRead<'_>, config: &SliceConfig) -> tenferro_tensor::Result<Tensor>;
        fn dynamic_slice_read(input: TensorRead<'_>, starts: TensorRead<'_>, sizes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn dynamic_update_slice_read(input: TensorRead<'_>, update: TensorRead<'_>, starts: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn pad_read(input: TensorRead<'_>, config: &PadConfig) -> tenferro_tensor::Result<Tensor>;
        fn concatenate_read(inputs: &[TensorRead<'_>], axis: usize) -> tenferro_tensor::Result<Tensor>;
        fn reverse_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorDot for NoScaleHookEngine {
    unused_engine_methods! {
        fn dot_general_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, config: &DotGeneralConfig) -> tenferro_tensor::Result<Tensor>;
    }
}

impl tenferro_tensor::SessionCachedDot for NoScaleHookEngine {}
impl TensorFusion for NoScaleHookEngine {}
impl TensorBuffer for NoScaleHookEngine {}

impl TensorDeviceTransfer for NoScaleHookEngine {
    fn upload_host_tensor(&mut self, tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.upload_host_tensor(tensor)
    }

    unused_engine_methods! {
        fn download_to_host(tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
    }
}

impl Engine for NoScaleHookEngine {}
