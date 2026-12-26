//! Overwrite destination tests for result-typed operations: abs, compare,
//! where_select, convert and cast (#3357).

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{CompareDir, DType, Dest, ErrorKind, Tensor, TensorWrite, TypedTensor};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

fn assert_bits(got: &Tensor, want: &Tensor, context: &str) -> TR<()> {
    assert_eq!(got.shape(), want.shape(), "{context}: shape");
    assert_eq!(got.dtype(), want.dtype(), "{context}: dtype");
    match got.dtype() {
        DType::F64 => {
            for (i, (g, w)) in got
                .as_slice::<f64>()?
                .iter()
                .zip(want.as_slice::<f64>()?)
                .enumerate()
            {
                assert_eq!(g.to_bits(), w.to_bits(), "{context}: f64[{i}]");
            }
        }
        DType::F32 => {
            for (i, (g, w)) in got
                .as_slice::<f32>()?
                .iter()
                .zip(want.as_slice::<f32>()?)
                .enumerate()
            {
                assert_eq!(g.to_bits(), w.to_bits(), "{context}: f32[{i}]");
            }
        }
        DType::C64 => {
            for (i, (g, w)) in got
                .as_slice::<Complex64>()?
                .iter()
                .zip(want.as_slice::<Complex64>()?)
                .enumerate()
            {
                assert_eq!(
                    (g.re.to_bits(), g.im.to_bits()),
                    (w.re.to_bits(), w.im.to_bits()),
                    "{context}: c64[{i}]"
                );
            }
        }
        DType::Bool => assert_eq!(
            got.as_slice::<bool>()?,
            want.as_slice::<bool>()?,
            "{context}: bool"
        ),
        other => return Err(format!("unexpected dtype {other:?}").into()),
    }
    Ok(())
}

fn assert_validation_unchanged<T>(
    result: tenferro_tensor::Result<T>,
    got: &Tensor,
    before: &Tensor,
    context: &str,
) -> TR<()> {
    let err = result.map(|_| ()).expect_err(context);
    assert!(
        matches!(err.kind(), ErrorKind::Validation(_)),
        "{context}: {err}"
    );
    assert_bits(got, before, context)
}

#[test]
fn abs_into_uses_the_real_result_type() -> TR<()> {
    let mut e = CpuEngine::serial();
    let values = vec![
        Complex64::new(3.0, 4.0),
        Complex64::new(-0.0, -0.0),
        Complex64::new(f64::NAN, 1.0),
        Complex64::new(-1.0, 2.0),
    ];
    let typed = TypedTensor::<Complex64>::from_vec_col_major(vec![2, 2], values)?;
    let erased = Tensor::from_typed(typed.duplicate()?);
    let want = erased.abs(&mut e)?;
    assert_eq!(want.dtype(), DType::F64);

    for poison in [f64::NAN, -0.0, f64::INFINITY] {
        let mut out_t = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![poison; 4])?;
        typed.abs_into(&mut e, Dest::overwrite(&mut out_t))?;
        assert_bits(&Tensor::from_typed(out_t), &want, "abs_into typed C64")?;

        let mut out_e = Tensor::from_vec_col_major(vec![2, 2], vec![poison; 4])?;
        erased.abs_into(&mut e, Dest::overwrite(&mut out_e))?;
        assert_bits(&out_e, &want, "abs_into erased C64")?;
    }

    // A typed f64 receiver writes a typed f64 destination.
    let real = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![-2.0, 1.5])?;
    let want_real = Tensor::from_typed(real.abs(&mut e)?);
    let mut out_real = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
    real.abs_into(&mut e, Dest::overwrite(&mut out_real))?;
    assert_bits(
        &Tensor::from_typed(out_real),
        &want_real,
        "abs_into typed f64",
    )?;

    // An erased destination with the input dtype is rejected before writing.
    let before = Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(9.0, 8.0); 4])?;
    let mut out = before.duplicate()?;
    let result = erased.abs_into(&mut e, Dest::overwrite(&mut out));
    assert_validation_unchanged(result, &out, &before, "abs_into input-typed dest")?;
    Ok(())
}

#[test]
fn compare_into_uses_the_bool_result_type() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = TypedTensor::<f64>::from_vec_col_major(
        vec![2, 3],
        vec![0.5, -1.25, 2.0, 0.75, 3.5, -0.25],
    )?;
    let b = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![0.5, 0.0, -1.0])?;
    let a_e = Tensor::from_typed(a.duplicate()?);
    let b_e = Tensor::from_typed(b.duplicate()?);
    for dir in [CompareDir::Eq, CompareDir::Lt, CompareDir::Ge] {
        let want = a_e.compare(&b_e, dir.clone(), &mut e)?;
        assert_eq!(want.dtype(), DType::Bool);
        assert_eq!(want.shape(), &[2, 3]);

        let mut out_t = TypedTensor::<bool>::from_vec_col_major(vec![2, 3], vec![false; 6])?;
        a.compare_into(&b, dir.clone(), &mut e, Dest::overwrite(&mut out_t))?;
        assert_bits(&Tensor::from_typed(out_t), &want, "compare_into typed")?;

        let mut out_e = Tensor::from_vec_col_major(vec![2, 3], vec![true; 6])?;
        a_e.compare_into(&b_e, dir, &mut e, Dest::overwrite(&mut out_e))?;
        assert_bits(&out_e, &want, "compare_into erased")?;
    }

    // An input-typed destination is rejected before writing.
    let before = Tensor::from_vec_col_major(vec![2, 3], vec![9.25_f64; 6])?;
    let mut out = before.duplicate()?;
    let result = a_e.compare_into(&b_e, CompareDir::Eq, &mut e, Dest::overwrite(&mut out));
    assert_validation_unchanged(result, &out, &before, "compare_into input-typed dest")?;
    Ok(())
}

#[test]
fn where_select_into_follows_the_selected_branch_type() -> TR<()> {
    let mut e = CpuEngine::serial();
    let condition = TypedTensor::<bool>::from_vec_col_major(vec![2, 1], vec![true, false])?;
    let on_true = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0; 6])?;
    let on_false = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![2.0, 3.0, 4.0])?;
    let want = Tensor::from_typed(condition.where_select(&on_true, &on_false, &mut e)?);
    assert_eq!(want.shape(), &[2, 3]);

    let mut out_t = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
    condition.where_select_into(&on_true, &on_false, &mut e, Dest::overwrite(&mut out_t))?;
    assert_bits(&Tensor::from_typed(out_t), &want, "where_select_into typed")?;

    // Erased condition with typed branches still writes a typed branch destination.
    let condition_e = Tensor::from_typed(condition.duplicate()?);
    let mut out_t2 = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
    condition_e.where_select_into(&on_true, &on_false, &mut e, Dest::overwrite(&mut out_t2))?;
    assert_bits(
        &Tensor::from_typed(out_t2),
        &want,
        "where_select_into erased condition",
    )?;

    // Erased branches with an erased destination.
    let on_true_e = Tensor::from_typed(on_true.duplicate()?);
    let on_false_e = Tensor::from_typed(on_false.duplicate()?);
    let mut out_e = Tensor::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
    condition_e.where_select_into(&on_true_e, &on_false_e, &mut e, Dest::overwrite(&mut out_e))?;
    assert_bits(&out_e, &want, "where_select_into erased")?;

    // A destination whose dtype differs from the branches is rejected.
    let before = Tensor::from_vec_col_major(vec![2, 3], vec![7.5_f32; 6])?;
    let mut out = before.duplicate()?;
    let result =
        condition_e.where_select_into(&on_true_e, &on_false_e, &mut e, Dest::overwrite(&mut out));
    assert_validation_unchanged(result, &out, &before, "where_select_into wrong dtype")?;

    // Typed complex branches use the complex branch destination.
    let c_true = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2],
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    )?;
    let c_false = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2],
        vec![Complex64::new(-1.0, 0.5), Complex64::new(0.0, 0.0)],
    )?;
    let cond2 = TypedTensor::<bool>::from_vec_col_major(vec![2], vec![true, false])?;
    let want_c = Tensor::from_typed(cond2.where_select(&c_true, &c_false, &mut e)?);
    let mut out_c = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2],
        vec![Complex64::new(f64::NAN, f64::NAN); 2],
    )?;
    cond2.where_select_into(&c_true, &c_false, &mut e, Dest::overwrite(&mut out_c))?;
    assert_bits(
        &Tensor::from_typed(out_c),
        &want_c,
        "where_select_into complex",
    )?;
    Ok(())
}

#[test]
fn convert_and_cast_into_validate_the_runtime_result_dtype() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![0.5_f64, -1.25, 2.0, 3.5])?;
    let typed = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![0.5, -1.25, 2.0, 3.5])?;

    // Checked widening conversion succeeds with matching destination dtype.
    let want_convert = a.convert(DType::C64, &mut e)?;
    let mut out =
        Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(f64::NAN, f64::NAN); 4])?;
    a.convert_into(DType::C64, &mut e, Dest::overwrite(&mut out))?;
    assert_bits(&out, &want_convert, "convert_into erased")?;

    let mut out_t =
        Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(f64::NAN, f64::NAN); 4])?;
    typed.convert_into(DType::C64, &mut e, Dest::overwrite(&mut out_t))?;
    assert_bits(&out_t, &want_convert, "convert_into typed receiver")?;

    // A destination of the input dtype differs from the selected result dtype.
    let before = Tensor::from_vec_col_major(vec![2, 2], vec![7.5_f64; 4])?;
    let mut out = before.duplicate()?;
    let result = a.convert_into(DType::C64, &mut e, Dest::overwrite(&mut out));
    assert_validation_unchanged(result, &out, &before, "convert_into input-typed dest")?;

    // A refused checked conversion errors like the allocating call and leaves
    // the destination untouched.
    let complex = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    )?;
    let alloc_err = complex
        .convert(DType::F64, &mut e)
        .expect_err("convert C64->F64");
    let before_c = Tensor::from_vec_col_major(vec![2], vec![9.0_f64, 8.0])?;
    let mut out_c = before_c.duplicate()?;
    let into_err = complex
        .convert_into(DType::F64, &mut e, Dest::overwrite(&mut out_c))
        .expect_err("convert_into C64->F64");
    assert_eq!(into_err.kind(), alloc_err.kind());
    assert_bits(&out_c, &before_c, "convert_into refused conversion")?;

    // Explicit lossy projection through cast.
    let want_cast = a.cast(DType::F32, &mut e)?;
    let mut out_f32 = Tensor::from_vec_col_major(vec![2, 2], vec![f32::NAN; 4])?;
    a.cast_into(DType::F32, &mut e, Dest::overwrite(&mut out_f32))?;
    assert_bits(&out_f32, &want_cast, "cast_into erased")?;

    let mut out_f32_t = Tensor::from_vec_col_major(vec![2, 2], vec![f32::NAN; 4])?;
    typed.cast_into(DType::F32, &mut e, Dest::overwrite(&mut out_f32_t))?;
    assert_bits(&out_f32_t, &want_cast, "cast_into typed receiver")?;

    let before_f64 = Tensor::from_vec_col_major(vec![2, 2], vec![7.5_f64; 4])?;
    let mut out_f64 = before_f64.duplicate()?;
    let result = a.cast_into(DType::F32, &mut e, Dest::overwrite(&mut out_f64));
    assert_validation_unchanged(result, &out_f64, &before_f64, "cast_into input-typed dest")?;
    Ok(())
}

#[derive(Clone, Copy)]
enum ResultOp {
    Abs,
    Compare,
    Where,
    Convert,
    Cast,
}

impl ResultOp {
    fn name(self) -> &'static str {
        match self {
            ResultOp::Abs => "abs_into",
            ResultOp::Compare => "compare_into",
            ResultOp::Where => "where_select_into",
            ResultOp::Convert => "convert_into",
            ResultOp::Cast => "cast_into",
        }
    }

    fn result_dtype(self) -> DType {
        match self {
            ResultOp::Compare => DType::Bool,
            ResultOp::Convert => DType::C64,
            ResultOp::Cast => DType::F32,
            ResultOp::Abs | ResultOp::Where => DType::F64,
        }
    }

    fn run(
        self,
        a: &Tensor,
        b: &Tensor,
        cond: &Tensor,
        e: &mut CpuEngine,
        dest: Dest<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            ResultOp::Abs => a.abs_into(e, dest),
            ResultOp::Compare => a.compare_into(b, CompareDir::Eq, e, dest),
            ResultOp::Where => cond.where_select_into(a, b, e, dest),
            ResultOp::Convert => a.convert_into(DType::C64, e, dest),
            ResultOp::Cast => a.cast_into(DType::F32, e, dest),
        }
    }
}

#[test]
fn result_type_into_rejects_modes_and_wrong_shapes_without_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![0.5_f64, -1.25, 2.0, 3.5])?;
    let b = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 3.0, -1.0])?;
    let cond = Tensor::from_vec_col_major(vec![2, 2], vec![true, false, true, false])?;
    let sentinel = vec![7.5_f64; 4];

    for op in [
        ResultOp::Abs,
        ResultOp::Compare,
        ResultOp::Where,
        ResultOp::Convert,
        ResultOp::Cast,
    ] {
        let label = op.name();
        // Undeclared modes are Unsupported and non-writing.
        for mode in ["accumulate", "scaled"] {
            let mut out = Tensor::from_vec_col_major(vec![2, 2], sentinel.clone())?;
            let before = out.duplicate()?;
            {
                let dest = if mode == "accumulate" {
                    Dest::accumulate(&mut out)
                } else {
                    Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
                };
                let err = op.run(&a, &b, &cond, &mut e, dest).expect_err(mode);
                assert_eq!(err.kind(), ErrorKind::Unsupported, "{label} {mode}: {err}");
            }
            assert_bits(&out, &before, &format!("{label} {mode}"))?;
        }

        // Wrong shape is a validation error and non-writing.
        let wrong_shape = vec![4];
        let mut out = match op.result_dtype() {
            DType::Bool => Tensor::from_vec_col_major(wrong_shape, vec![true; 4])?,
            DType::C64 => {
                Tensor::from_vec_col_major(wrong_shape, vec![Complex64::new(9.0, 8.0); 4])?
            }
            DType::F32 => Tensor::from_vec_col_major(wrong_shape, vec![9.0_f32; 4])?,
            _ => Tensor::from_vec_col_major(wrong_shape, sentinel.clone())?,
        };
        let before = out.duplicate()?;
        let result = {
            let dest = Dest::overwrite(&mut out);
            op.run(&a, &b, &cond, &mut e, dest)
        };
        assert_validation_unchanged(result, &out, &before, &format!("{label} wrong shape"))?;
    }
    Ok(())
}
