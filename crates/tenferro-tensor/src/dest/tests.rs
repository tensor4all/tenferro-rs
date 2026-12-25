use super::*;
use crate::ErrorKind;

#[test]
fn overwrite_maps_to_overwrite_accumulation() {
    let (out, accum) = Dest::Overwrite(1)
        .into_accumulation(DType::F64, Conj::No, Conj::No)
        .unwrap();
    assert_eq!(out, 1);
    assert_eq!(
        accum,
        DotGeneralAccumulation::overwrite(DType::F64).unwrap()
    );
}

#[test]
fn accumulate_maps_to_add_to() {
    let (_, accum) = Dest::Accumulate(())
        .into_accumulation(DType::C64, Conj::No, Conj::No)
        .unwrap();
    assert_eq!(accum, DotGeneralAccumulation::add_to(DType::C64).unwrap());
}

#[test]
fn scaled_keeps_alpha_beta_and_conj_flags() {
    let dest = Dest::Scaled {
        out: (),
        alpha: 2.0_f32.into(),
        beta: 3.0_f32.into(),
    };
    let (_, accum) = dest
        .into_accumulation(DType::F32, Conj::Yes, Conj::No)
        .unwrap();
    assert_eq!(accum.alpha, ContractionScalar::F32(2.0));
    assert_eq!(accum.beta, ContractionScalar::F32(3.0));
    assert!(accum.lhs_conj);
    assert!(!accum.rhs_conj);

    let (_, accum) = Dest::Overwrite(())
        .into_accumulation(DType::F32, Conj::No, Conj::Yes)
        .unwrap();
    assert!(!accum.lhs_conj);
    assert!(accum.rhs_conj);
}

#[test]
fn scaled_dtype_mismatch_is_validation_error() {
    let dest = Dest::Scaled {
        out: (),
        alpha: 1.0_f64.into(),
        beta: 0.0_f32.into(),
    };
    let err = dest
        .into_accumulation(DType::F64, Conj::No, Conj::No)
        .unwrap_err();
    assert!(matches!(err.kind(), ErrorKind::Validation(_)));
    assert!(matches!(
        err,
        Error::Validation {
            source: ValidationError::DTypeMismatch { .. },
            ..
        }
    ));
}

#[test]
fn unsupported_dtype_is_validation_error() {
    let err = Dest::Overwrite(())
        .into_accumulation(DType::I32, Conj::No, Conj::No)
        .unwrap_err();
    assert!(matches!(err, Error::Validation { .. }));
}

#[test]
fn accessors_and_scalar_conversions() {
    let dest = Dest::<i32>::scaled(4, 1.0_f64, Complex64::new(0.0, 1.0));
    assert_eq!(dest.mode(), DestMode::Scaled);
    assert_eq!(*dest.target(), 4);
    assert_eq!(dest.into_target(), 4);
    assert_eq!(
        ContractionScalar::from(Complex32::new(1.0, 0.0)),
        ContractionScalar::C32(Complex32::new(1.0, 0.0))
    );
    assert_eq!(Conj::default(), Conj::No);
}

#[test]
fn validate_mode_accepts_declared_modes_and_rejects_undeclared_modes() {
    let overwrite = Dest::Overwrite(());
    let accumulate = Dest::Accumulate(());
    let scaled = Dest::Scaled {
        out: (),
        alpha: ContractionScalar::F64(1.0),
        beta: ContractionScalar::F64(0.0),
    };

    overwrite
        .validate_mode("add_into", &[DestMode::Overwrite])
        .unwrap();
    for rejected in [&accumulate, &scaled] {
        let err = rejected
            .validate_mode("add_into", &[DestMode::Overwrite])
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);
        assert!(err.to_string().contains("add_into"), "{err}");
    }

    let accum_modes = [DestMode::Overwrite, DestMode::Accumulate];
    overwrite.validate_mode("op_into", &accum_modes).unwrap();
    accumulate.validate_mode("op_into", &accum_modes).unwrap();
    let err = scaled.validate_mode("op_into", &accum_modes).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported);

    let all_modes = [DestMode::Overwrite, DestMode::Accumulate, DestMode::Scaled];
    for dest in [&overwrite, &accumulate, &scaled] {
        dest.validate_mode("dot_general_into", &all_modes).unwrap();
    }
}

#[test]
fn into_overwrite_target_handles_typed_and_erased_writers_without_mutating_on_reject() {
    use crate::{TypedTensor, TypedTensorWrite};

    let sentinel = [7.5_f64, -0.0, 9.25];
    let mut typed = TypedTensor::<f64>::from_vec_col_major(vec![3], sentinel.to_vec()).unwrap();
    let target = Dest::<TypedTensorWrite<'_, f64>>::overwrite(&mut typed)
        .into_overwrite_target("neg_into")
        .unwrap();
    assert_eq!(target.into_tensor_write().shape(), &[3]);

    for mode in [DestMode::Accumulate, DestMode::Scaled] {
        let dest: Dest<TypedTensorWrite<'_, f64>> = match mode {
            DestMode::Accumulate => Dest::accumulate(&mut typed),
            DestMode::Scaled => Dest::scaled(&mut typed, 2.0_f64, 0.5_f64),
            DestMode::Overwrite => unreachable!(),
        };
        let err = dest.into_overwrite_target("neg_into").unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);
        assert_eq!(
            typed
                .host_data()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            sentinel.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        );
    }

    let mut erased = Tensor::from_vec_col_major(vec![3], sentinel.to_vec()).unwrap();
    let target = Dest::<TensorWrite<'_>>::overwrite(&mut erased)
        .into_overwrite_target("add_into")
        .unwrap();
    assert_eq!(target.shape(), &[3]);

    let err = Dest::<TensorWrite<'_>>::accumulate(&mut erased)
        .into_overwrite_target("add_into")
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert_eq!(
        erased
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        sentinel.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
}

#[test]
fn map_target_preserves_mode_and_scalars_when_erasing_typed_writer() {
    use crate::{Repr, Typed, TypedTensor, TypedTensorWrite};

    let mut typed = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap();

    let overwrite = Dest::<TypedTensorWrite<'_, f64>>::overwrite(&mut typed)
        .map_target(<Typed<f64> as Repr>::erase_write);
    assert_eq!(overwrite.mode(), DestMode::Overwrite);
    assert_eq!(overwrite.target().dtype(), DType::F64);
    assert_eq!(overwrite.target().shape(), &[2]);

    let accumulate = Dest::<TypedTensorWrite<'_, f64>>::accumulate(&mut typed)
        .map_target(<Typed<f64> as Repr>::erase_write);
    assert_eq!(accumulate.mode(), DestMode::Accumulate);
    assert_eq!(accumulate.target().dtype(), DType::F64);

    let scaled = Dest::<TypedTensorWrite<'_, f64>>::scaled(&mut typed, 3.0_f64, 0.5_f64)
        .map_target(<Typed<f64> as Repr>::erase_write);
    match scaled {
        Dest::Scaled { out, alpha, beta } => {
            assert_eq!(out.dtype(), DType::F64);
            assert_eq!(alpha, ContractionScalar::F64(3.0));
            assert_eq!(beta, ContractionScalar::F64(0.5));
        }
        other => panic!("expected Dest::Scaled, got {other:?}"),
    }
}

#[test]
fn validate_scaled_scalars_checks_scaled_coefficients_only() {
    Dest::Overwrite(())
        .validate_scaled_scalars("op_into", DType::I32)
        .unwrap();
    Dest::Accumulate(())
        .validate_scaled_scalars("op_into", DType::Bool)
        .unwrap();

    Dest::Scaled {
        out: (),
        alpha: ContractionScalar::F64(2.0),
        beta: ContractionScalar::F64(0.0),
    }
    .validate_scaled_scalars("dot_general_into", DType::F64)
    .unwrap();

    let bad_alpha = Dest::Scaled {
        out: (),
        alpha: ContractionScalar::F32(2.0),
        beta: ContractionScalar::F64(0.0),
    }
    .validate_scaled_scalars("dot_general_into", DType::F64)
    .unwrap_err();
    assert!(matches!(
        bad_alpha,
        Error::Validation {
            op: "dot_general_into",
            source: ValidationError::DTypeMismatch {
                expected: DType::F64,
                actual: DType::F32,
            },
        }
    ));

    let bad_beta = Dest::Scaled {
        out: (),
        alpha: ContractionScalar::F64(2.0),
        beta: ContractionScalar::C64(Complex64::new(1.0, 0.0)),
    }
    .validate_scaled_scalars("dot_general_into", DType::F64)
    .unwrap_err();
    assert!(matches!(
        bad_beta,
        Error::Validation {
            op: "dot_general_into",
            source: ValidationError::DTypeMismatch {
                expected: DType::F64,
                actual: DType::C64,
            },
        }
    ));
}
