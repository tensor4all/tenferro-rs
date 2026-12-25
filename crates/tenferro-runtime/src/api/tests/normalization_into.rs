//! Overwrite destinations for the normalization and softmax families (#3362).
//!
//! Every operation is compared with its allocating spelling on ordinary,
//! large-magnitude, masked, all-masked, constant-row and affine inputs, through
//! erased and typed receivers, owned and strided destinations. Invalid modes,
//! metadata and operands must leave a sentinel destination untouched.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    Dest, ErrorKind, Tensor, TensorScalar, TensorViewMut, TensorWrite, TypedTensor,
    TypedTensorViewMut,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

trait TestFloat: TensorScalar + Copy + std::fmt::Debug {
    fn from_f64(value: f64) -> Self;
    fn bits(self) -> u64;
    fn poison() -> Self;
}

impl TestFloat for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    fn poison() -> Self {
        f32::NAN
    }
}

impl TestFloat for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    fn bits(self) -> u64 {
        self.to_bits()
    }

    fn poison() -> Self {
        f64::NAN
    }
}

fn tensor<T: TestFloat>(shape: &[usize], values: &[f64]) -> TR<Tensor> {
    Ok(Tensor::from_vec_col_major(
        shape.to_vec(),
        values.iter().map(|&x| T::from_f64(x)).collect(),
    )?)
}

fn assert_tensor_bits<T: TestFloat>(got: &Tensor, want: &Tensor, context: &str) -> TR<()> {
    assert_eq!(got.shape(), want.shape(), "{context}: shape");
    assert_eq!(got.dtype(), want.dtype(), "{context}: dtype");
    for (index, (g, w)) in got
        .as_slice::<T>()?
        .iter()
        .zip(want.as_slice::<T>()?)
        .enumerate()
    {
        assert_eq!(
            g.bits(),
            w.bits(),
            "{context}: element {index}: {g:?} vs {w:?}"
        );
    }
    Ok(())
}

fn poison_tensor<T: TestFloat>(shape: &[usize], poison: T) -> TR<Tensor> {
    let len = shape.iter().product();
    Ok(Tensor::from_vec_col_major(
        shape.to_vec(),
        vec![poison; len],
    )?)
}

fn check_softmax_parity<T: TestFloat>() -> TR<()> {
    let mut e = CpuEngine::serial();
    let cases: [(&str, &[usize], &[f64], isize); 3] = [
        ("ordinary", &[2, 3], &[0.5, -1.25, 2.0, 0.75, 3.5, -0.25], 1),
        (
            "large-magnitude",
            &[2, 3],
            &[1000.0, 1000.5, 999.0, -1000.0, -999.0, -1001.0],
            1,
        ),
        (
            "signed-axis",
            &[2, 3],
            &[0.5, -1.25, 2.0, 0.75, 3.5, -0.25],
            -1,
        ),
    ];
    for (label, shape, values, axis) in cases {
        let a = tensor::<T>(shape, values)?;
        let want = a.softmax(axis, &mut e)?;
        let want_log = a.log_softmax(axis, &mut e)?;
        for poison in [T::poison(), T::from_f64(f64::INFINITY), T::from_f64(-0.0)] {
            let mut out = poison_tensor::<T>(shape, poison)?;
            a.softmax_into(axis, &mut e, Dest::overwrite(&mut out))?;
            assert_tensor_bits::<T>(&out, &want, &format!("softmax {label}"))?;

            let mut out = poison_tensor::<T>(shape, poison)?;
            a.log_softmax_into(axis, &mut e, Dest::overwrite(&mut out))?;
            assert_tensor_bits::<T>(&out, &want_log, &format!("log_softmax {label}"))?;
        }
    }
    Ok(())
}

fn check_masked_softmax_parity<T: TestFloat>() -> TR<()> {
    let mut e = CpuEngine::serial();
    let shape = [2usize, 3];
    let ordinary = [0.5, -1.25, 2.0, 0.75, 3.5, -0.25];
    let large = [1000.0, 1000.5, 999.0, -1000.0, -999.0, -1001.0];
    let full_mask = [true, false, true, true, true, false];
    // Shape [2, 1] broadcasts over axis 1; the second row is all masked.
    let broadcast_mask = [true, false];
    for (label, values, mask_shape, mask_values) in [
        ("full-mask", &ordinary[..], &[2usize, 3][..], &full_mask[..]),
        (
            "broadcast-all-masked",
            &ordinary[..],
            &[2usize, 1][..],
            &broadcast_mask[..],
        ),
        (
            "large-magnitude-masked",
            &large[..],
            &[2usize, 3][..],
            &full_mask[..],
        ),
    ] {
        let a = tensor::<T>(&shape, values)?;
        let mask = Tensor::from_vec_col_major(mask_shape.to_vec(), mask_values.to_vec())?;
        let want = a.masked_softmax(&mask, 1, &mut e)?;
        let want_log = a.masked_log_softmax(&mask, 1, &mut e)?;
        let mut out = poison_tensor::<T>(&shape, T::poison())?;
        a.masked_softmax_into(&mask, 1, &mut e, Dest::overwrite(&mut out))?;
        assert_tensor_bits::<T>(&out, &want, &format!("masked_softmax {label}"))?;

        let mut out = poison_tensor::<T>(&shape, T::poison())?;
        a.masked_log_softmax_into(&mask, 1, &mut e, Dest::overwrite(&mut out))?;
        assert_tensor_bits::<T>(&out, &want_log, &format!("masked_log_softmax {label}"))?;
    }
    Ok(())
}

fn check_norm_parity<T: TestFloat>() -> TR<()> {
    let mut e = CpuEngine::serial();
    let shape = [2usize, 3];
    let weight = tensor::<T>(&[3], &[1.25, -0.5, 2.0])?;
    let bias = tensor::<T>(&[3], &[0.25, -1.5, 3.0])?;
    let cases: [(&str, &[f64]); 3] = [
        ("ordinary", &[0.5, -1.25, 2.0, 0.75, 3.5, -0.25]),
        (
            "large-magnitude",
            &[1.0e8, -2.0e8, 3.0e8, -4.0e8, 5.0e8, -6.0e8],
        ),
        ("constant-rows", &[5.0, 5.0, 5.0, -2.0, -2.0, -2.0]),
    ];
    for (label, values) in cases {
        let a = tensor::<T>(&shape, values)?;
        for (affine, w, b) in [
            ("none", None, None),
            ("weight", Some(&weight), None),
            ("bias", None, Some(&bias)),
            ("both", Some(&weight), Some(&bias)),
        ] {
            for axis in [1isize, -1] {
                let context = format!("layer_norm {label} {affine} axis {axis}");
                let want = a.layer_norm(axis, w, b, 1e-5, &mut e)?;
                let mut out = poison_tensor::<T>(&shape, T::poison())?;
                a.layer_norm_into(axis, w, b, 1e-5, &mut e, Dest::overwrite(&mut out))?;
                assert_tensor_bits::<T>(&out, &want, &context)?;

                let context = format!("rms_norm {label} {affine} axis {axis}");
                let want = a.rms_norm(axis, w, b, 1e-5, &mut e)?;
                let mut out = poison_tensor::<T>(&shape, T::poison())?;
                a.rms_norm_into(axis, w, b, 1e-5, &mut e, Dest::overwrite(&mut out))?;
                assert_tensor_bits::<T>(&out, &want, &context)?;
            }
        }
    }
    Ok(())
}

#[test]
fn softmax_family_into_matches_allocating_bit_for_bit() -> TR<()> {
    check_softmax_parity::<f32>()?;
    check_softmax_parity::<f64>()?;
    check_masked_softmax_parity::<f32>()?;
    check_masked_softmax_parity::<f64>()
}

#[test]
fn normalization_into_matches_allocating_bit_for_bit() -> TR<()> {
    check_norm_parity::<f32>()?;
    check_norm_parity::<f64>()
}

#[test]
fn typed_receivers_write_typed_destinations() -> TR<()> {
    let mut e = CpuEngine::serial();
    let values = [0.5_f64, -1.25, 2.0, 0.75, 3.5, -0.25];
    let a = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], values.to_vec())?;
    let mask = TypedTensor::<bool>::from_vec_col_major(vec![2, 1], vec![true, false])?;
    let weight = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.25, -0.5, 2.0])?;
    let bias = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![0.25, -1.5, 3.0])?;
    let poison = || TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6]);

    let mut out = poison()?;
    a.softmax_into(1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(out.host_data()?, a.softmax(1, &mut e)?.host_data()?);

    let mut out = poison()?;
    a.log_softmax_into(1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(out.host_data()?, a.log_softmax(1, &mut e)?.host_data()?);

    let mut out = poison()?;
    a.masked_softmax_into(&mask, 1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(
        out.host_data()?,
        a.masked_softmax(&mask, 1, &mut e)?.host_data()?
    );

    let mut out = poison()?;
    a.masked_log_softmax_into(&mask, 1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(
        out.host_data()?,
        a.masked_log_softmax(&mask, 1, &mut e)?.host_data()?
    );

    let mut out = poison()?;
    a.layer_norm_into(
        1,
        Some(&weight),
        Some(&bias),
        1e-5,
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(
        out.host_data()?,
        a.layer_norm(1, Some(&weight), Some(&bias), 1e-5, &mut e)?
            .host_data()?
    );

    let mut out = poison()?;
    a.rms_norm_into(
        1,
        Some(&weight),
        Some(&bias),
        1e-5,
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(
        out.host_data()?,
        a.rms_norm(1, Some(&weight), Some(&bias), 1e-5, &mut e)?
            .host_data()?
    );
    Ok(())
}

fn check_guarded_destination(
    label: &str,
    want: &Tensor,
    run: impl FnOnce(&mut CpuEngine, Dest<TensorWrite<'_>>) -> tenferro_tensor::Result<()>,
) -> TR<()> {
    let mut e = CpuEngine::serial();
    let shape = want.shape().to_vec();
    assert_eq!(shape.len(), 2);
    let (rows, cols) = (shape[0], shape[1]);
    let guard = 777.25_f64;
    let strides = [2isize, 2 * rows as isize + 1];
    let offset = 3isize;
    let len = 2 * rows * cols + cols + 8;
    let mut data = vec![guard; len];
    let mut expected = vec![guard; len];
    let want_slice = want.as_slice::<f64>()?;
    for col in 0..cols {
        for row in 0..rows {
            let slot = (offset + row as isize * strides[0] + col as isize * strides[1]) as usize;
            data[slot] = f64::NAN;
            expected[slot] = want_slice[row + col * rows];
        }
    }
    let view = TypedTensorViewMut::from_slice(shape, strides, offset, &mut data)?;
    run(&mut e, Dest::overwrite(TensorViewMut::F64(view)))?;
    for (index, (&got, &want)) in data.iter().zip(&expected).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: slot {index}: {got:?} vs {want:?}"
        );
    }
    Ok(())
}

#[test]
fn strided_destinations_preserve_guard_elements() -> TR<()> {
    let mut e = CpuEngine::serial();
    let shape = [2usize, 3];
    let values = [0.5_f64, -1.25, 2.0, 0.75, 3.5, -0.25];
    let a = Tensor::from_vec_col_major(shape.to_vec(), values.to_vec())?;
    let mask = Tensor::from_vec_col_major(vec![2, 1], vec![true, false])?;
    let weight = Tensor::from_vec_col_major(vec![3], vec![1.25, -0.5, 2.0])?;
    let bias = Tensor::from_vec_col_major(vec![3], vec![0.25, -1.5, 3.0])?;

    let want = a.softmax(1, &mut e)?;
    check_guarded_destination("softmax", &want, |e, dest| a.softmax_into(1, e, dest))?;
    let want = a.log_softmax(1, &mut e)?;
    check_guarded_destination("log_softmax", &want, |e, dest| {
        a.log_softmax_into(1, e, dest)
    })?;
    let want = a.masked_softmax(&mask, 1, &mut e)?;
    check_guarded_destination("masked_softmax", &want, |e, dest| {
        a.masked_softmax_into(&mask, 1, e, dest)
    })?;
    let want = a.masked_log_softmax(&mask, 1, &mut e)?;
    check_guarded_destination("masked_log_softmax", &want, |e, dest| {
        a.masked_log_softmax_into(&mask, 1, e, dest)
    })?;
    let want = a.layer_norm(1, Some(&weight), Some(&bias), 1e-5, &mut e)?;
    check_guarded_destination("layer_norm", &want, |e, dest| {
        a.layer_norm_into(1, Some(&weight), Some(&bias), 1e-5, e, dest)
    })?;
    let want = a.rms_norm(1, Some(&weight), Some(&bias), 1e-5, &mut e)?;
    check_guarded_destination("rms_norm", &want, |e, dest| {
        a.rms_norm_into(1, Some(&weight), Some(&bias), 1e-5, e, dest)
    })
}

fn check_refused_destinations<F>(shape: &[usize], sentinel: &[f64], mut run: F) -> TR<()>
where
    F: FnMut(&mut CpuEngine, Dest<TensorWrite<'_>>) -> tenferro_tensor::Result<()>,
{
    let mut e = CpuEngine::serial();
    let len = shape.iter().product::<usize>();
    for (label, mode) in [("accumulate", 0), ("scaled", 1)] {
        let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.to_vec())?;
        let before = out.as_slice::<f64>()?.to_vec();
        let result = match mode {
            0 => run(&mut e, Dest::accumulate(&mut out)),
            _ => run(&mut e, Dest::scaled(&mut out, 2.0_f64, 0.0_f64)),
        };
        let err = result.expect_err(label);
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{label}: {err}");
        assert_eq!(out.as_slice::<f64>()?, &before[..], "{label} wrote");
    }

    let wrong_shape = if len == 1 { vec![1, 1] } else { vec![len] };
    let mut out = Tensor::from_vec_col_major(wrong_shape, sentinel[..len].to_vec())?;
    let before = out.as_slice::<f64>()?.to_vec();
    let err = run(&mut e, Dest::overwrite(&mut out)).expect_err("wrong shape");
    assert!(
        matches!(err.kind(), ErrorKind::Validation(_)),
        "wrong shape: {err}"
    );
    assert_eq!(out.as_slice::<f64>()?, &before[..], "wrong shape wrote");

    let mut out = Tensor::from_vec_col_major(shape.to_vec(), vec![7.5_f32; len])?;
    let before = out.as_slice::<f32>()?.to_vec();
    let err = run(&mut e, Dest::overwrite(&mut out)).expect_err("wrong dtype");
    assert!(
        matches!(err.kind(), ErrorKind::Validation(_)),
        "wrong dtype: {err}"
    );
    assert_eq!(out.as_slice::<f32>()?, &before[..], "wrong dtype wrote");
    Ok(())
}

#[test]
fn invalid_destinations_are_refused_before_any_write() -> TR<()> {
    let shape = [2usize, 3];
    let sentinel = [7.5_f64; 6];
    let values = [0.5_f64, -1.25, 2.0, 0.75, 3.5, -0.25];
    let a = Tensor::from_vec_col_major(shape.to_vec(), values.to_vec())?;
    let mask = Tensor::from_vec_col_major(vec![2, 1], vec![true, false])?;
    let weight = Tensor::from_vec_col_major(vec![3], vec![1.25, -0.5, 2.0])?;
    let bias = Tensor::from_vec_col_major(vec![3], vec![0.25, -1.5, 3.0])?;

    check_refused_destinations(&shape, &sentinel, |e, dest| a.softmax_into(1, e, dest))?;
    check_refused_destinations(&shape, &sentinel, |e, dest| a.log_softmax_into(1, e, dest))?;
    check_refused_destinations(&shape, &sentinel, |e, dest| {
        a.masked_softmax_into(&mask, 1, e, dest)
    })?;
    check_refused_destinations(&shape, &sentinel, |e, dest| {
        a.masked_log_softmax_into(&mask, 1, e, dest)
    })?;
    check_refused_destinations(&shape, &sentinel, |e, dest| {
        a.layer_norm_into(1, Some(&weight), Some(&bias), 1e-5, e, dest)
    })?;
    check_refused_destinations(&shape, &sentinel, |e, dest| {
        a.rms_norm_into(1, Some(&weight), Some(&bias), 1e-5, e, dest)
    })
}

fn assert_validation_without_write(
    out: &mut Tensor,
    before: &[f64],
    result: tenferro_tensor::Result<()>,
    context: &str,
) -> TR<()> {
    let err = result.expect_err(context);
    assert!(
        matches!(err.kind(), ErrorKind::Validation(_)),
        "{context}: {err}"
    );
    assert_eq!(out.as_slice::<f64>()?, before, "{context} wrote");
    Ok(())
}

#[test]
fn invalid_operands_are_refused_before_any_write() -> TR<()> {
    let mut e = CpuEngine::serial();
    let shape = [2usize, 3];
    let sentinel = [7.5_f64; 6];
    let values = [0.5_f64, -1.25, 2.0, 0.75, 3.5, -0.25];
    let a = Tensor::from_vec_col_major(shape.to_vec(), values.to_vec())?;
    let bad_mask_shape = Tensor::from_vec_col_major(vec![2], vec![true, false])?;
    let bad_mask_dtype = Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 0.0])?;
    let bad_weight_shape = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    let bad_weight_dtype = Tensor::from_vec_col_major(vec![3], vec![1.0_f32, 2.0, 3.0])?;

    for axis in [2isize, -3] {
        for (label, call) in [("softmax", 0), ("log_softmax", 1)] {
            let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.to_vec())?;
            let result = if call == 0 {
                a.softmax_into(axis, &mut e, Dest::overwrite(&mut out))
            } else {
                a.log_softmax_into(axis, &mut e, Dest::overwrite(&mut out))
            };
            assert_validation_without_write(
                &mut out,
                &sentinel,
                result,
                &format!("{label} axis {axis}"),
            )?;
        }
        for (label, call) in [("masked_softmax", 0), ("masked_log_softmax", 1)] {
            let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.to_vec())?;
            let result = if call == 0 {
                a.masked_softmax_into(&bad_mask_shape, axis, &mut e, Dest::overwrite(&mut out))
            } else {
                a.masked_log_softmax_into(&bad_mask_shape, axis, &mut e, Dest::overwrite(&mut out))
            };
            assert_validation_without_write(
                &mut out,
                &sentinel,
                result,
                &format!("{label} axis {axis}"),
            )?;
        }
        for (label, call) in [("layer_norm", 0), ("rms_norm", 1)] {
            let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.to_vec())?;
            let result = if call == 0 {
                a.layer_norm_into(axis, None, None, 1e-5, &mut e, Dest::overwrite(&mut out))
            } else {
                a.rms_norm_into(axis, None, None, 1e-5, &mut e, Dest::overwrite(&mut out))
            };
            assert_validation_without_write(
                &mut out,
                &sentinel,
                result,
                &format!("{label} axis {axis}"),
            )?;
        }
    }

    // Invalid mask shape and dtype.
    for mask in [&bad_mask_shape, &bad_mask_dtype] {
        let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.to_vec())?;
        let result = a.masked_softmax_into(mask, 1, &mut e, Dest::overwrite(&mut out));
        assert_validation_without_write(&mut out, &sentinel, result, "bad mask")?;
    }

    // Invalid eps and affine parameters.
    for eps in [-1.0, f64::NAN] {
        for (label, call) in [("layer_norm", 0), ("rms_norm", 1)] {
            let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.to_vec())?;
            let result = if call == 0 {
                a.layer_norm_into(1, None, None, eps, &mut e, Dest::overwrite(&mut out))
            } else {
                a.rms_norm_into(1, None, None, eps, &mut e, Dest::overwrite(&mut out))
            };
            assert_validation_without_write(
                &mut out,
                &sentinel,
                result,
                &format!("{label} eps {eps}"),
            )?;
        }
    }
    for (label, weight, bias) in [
        ("weight shape", Some(&bad_weight_shape), None),
        ("weight dtype", Some(&bad_weight_dtype), None),
        ("bias shape", None, Some(&bad_weight_shape)),
    ] {
        let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.to_vec())?;
        let result = a.layer_norm_into(1, weight, bias, 1e-5, &mut e, Dest::overwrite(&mut out));
        assert_validation_without_write(&mut out, &sentinel, result, label)?;
    }
    Ok(())
}
