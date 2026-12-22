use tenferro_tensor::{DType, DotGeneralConfig, ValidationError};

use super::*;

fn f64_type(shape: &[usize]) -> TensorType {
    TensorType::new(shape.to_vec(), DType::F64, "test tensor").unwrap()
}

fn f64_value(name: &str, shape: &[usize]) -> Value {
    Value {
        name: name.to_string(),
        ty: f64_type(shape),
    }
}

#[test]
fn helper_errors_preserve_diagnostic_context() {
    let err = require_input_count("stablehlo.test", &[], 1).unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message }
            if message == "stablehlo.test expected 1 inputs, got 0"
    ));
}

#[test]
fn lowering_helpers_reject_invalid_internal_shapes() {
    let mut emitter = Emitter::default();
    let non_scalar = f64_type(&[1]);
    let err = lower_constant(
        DType::F64,
        &1.0_f64.to_le_bytes(),
        &non_scalar,
        &mut emitter,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message }
            if message == "ExecOp::Constant must lower as a scalar tensor"
    ));

    let input = f64_value("%arg0", &[2, 3]);
    let output_ty = f64_type(&[2]);
    let err = emit_transpose(&input, &[1, 0], &output_ty, &mut emitter).unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message }
            if message.contains("transpose permutation length 2")
                && message.contains("output rank 1")
    ));

    let output_ty = f64_type(&[3, 2]);
    for perm in [&[1, 1][..], &[2, 0][..]] {
        let err = emit_transpose(&input, perm, &output_ty, &mut emitter).unwrap_err();
        assert!(matches!(
            err,
            Error::InvalidProgram { ref message }
                if message.contains("transpose permutation must be a bijection")
        ));
    }
}

#[test]
fn constant_lowering_rejects_malformed_literal_bytes() {
    let mut emitter = Emitter::default();
    let scalar_f32 = TensorType::scalar(DType::F32, "test scalar").unwrap();
    let err = lower_constant(DType::F32, &[0, 1, 2], &scalar_f32, &mut emitter).unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message } if message == "F32 constant expected 4 bytes, got 3"
    ));

    let scalar_f64 = TensorType::scalar(DType::F64, "test scalar").unwrap();
    let err = lower_constant(
        DType::F64,
        &[0, 1, 2, 3, 4, 5, 6],
        &scalar_f64,
        &mut emitter,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message } if message == "F64 constant expected 8 bytes, got 7"
    ));
}

#[test]
fn special_float_literals_preserve_dtype_width_and_nan_payload() {
    assert_eq!(format_f32(f32::from_bits(0x7fc0_1234)), "0x7fc01234");
    assert_eq!(format_f32(f32::INFINITY), "0x7f800000");
    assert_eq!(format_f32(f32::NEG_INFINITY), "0xff800000");

    assert_eq!(
        format_f64(f64::from_bits(0x7ff8_0000_0000_1234)),
        "0x7ff8000000001234"
    );
    assert_eq!(format_f64(f64::INFINITY), "0x7ff0000000000000");
    assert_eq!(format_f64(f64::NEG_INFINITY), "0xfff0000000000000");
}

/// The literal of the single `dense<...>` constant that `lower_constant` emits for `bytes`.
fn lowered_literal(dtype: DType, bytes: &[u8]) -> String {
    let mut emitter = Emitter::default();
    let ty = TensorType::scalar(dtype, "test scalar").unwrap();
    lower_constant(dtype, bytes, &ty, &mut emitter).unwrap();
    let text = emitter.finish().join("\n");
    let (_, rest) = text.split_once("dense<").unwrap();
    rest.split_once('>').unwrap().0.to_string()
}

/// MLIR's decimal float literal has a mantissa with a decimal point.
fn assert_mlir_float_syntax(literal: &str) {
    let (mantissa, _) = literal.split_once('e').unwrap();
    let (integer, fraction) = mantissa.trim_start_matches('-').split_once('.').unwrap();
    assert!(!integer.is_empty() && integer.bytes().all(|b| b.is_ascii_digit()));
    assert!(!fraction.is_empty() && fraction.bytes().all(|b| b.is_ascii_digit()));
}

#[test]
fn finite_f64_constants_round_trip_exactly() {
    for value in [
        0.797_884_560_802_865_4,
        1.0 / 3.0,
        1.0,
        -5.0e-1,
        -0.0,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
    ] {
        let literal = lowered_literal(DType::F64, &value.to_le_bytes());
        assert_mlir_float_syntax(&literal);
        assert_eq!(literal.parse::<f64>().unwrap().to_bits(), value.to_bits());
    }
}

#[test]
fn finite_f32_constants_round_trip_exactly() {
    for value in [
        0.797_884_6_f32,
        1.0 / 3.0,
        1.0,
        -5.0e-1,
        -0.0,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
    ] {
        let literal = lowered_literal(DType::F32, &value.to_le_bytes());
        assert_mlir_float_syntax(&literal);
        assert_eq!(literal.parse::<f32>().unwrap().to_bits(), value.to_bits());
    }
}

#[test]
fn extension_lowering_uses_typed_outcome_not_option_protocol() {
    let source = include_str!("../program.rs");
    let region = source
        .split_once("fn lower_extension_operation")
        .and_then(|(_, rest)| rest.split_once("fn lower_program"))
        .map(|(body, _)| body)
        .unwrap_or(source);

    assert!(region.contains("ExtensionStandardLowering::Lowered"));
    assert!(region.contains("ExtensionStandardLowering::Unsupported"));
    assert!(!region.contains("let Some(output_refs)"));
}

#[test]
fn dot_shape_rejects_invalid_dimension_config() {
    let err = stablehlo_dot_shape(
        &[2, 3],
        &[3, 4],
        &DotGeneralConfig {
            lhs_contracting_dims: [2].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        },
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::Tensor(tenferro_tensor::Error::Validation {
            source: ValidationError::AxisOutOfBounds { axis: 2, rank: 2 },
            ..
        })
    ));
}
