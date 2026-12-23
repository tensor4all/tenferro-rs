use tenferro_runtime::{GraphCompiler, TraceContext};
use tenferro_tensor::{DType, Tensor};

use super::{compile_options_proto, input_specs, validate_inputs_against_specs, TensorSpec};
use crate::Error;

#[test]
fn compile_options_proto_sets_column_major_result_layout() {
    let bytes = compile_options_proto(&[TensorSpec {
        dtype: DType::F32,
        shape: vec![2, 3],
    }])
    .unwrap();

    assert_eq!(
        bytes,
        vec![
            0x1a, 0x12, 0x12, 0x0c, 0x10, 0x0b, 0x18, 0x02, 0x18, 0x03, 0x2a, 0x04, 0x08, 0x00,
            0x08, 0x01, 0x20, 0x01, 0x28, 0x01,
        ]
    );
}

#[test]
fn validate_inputs_against_specs_checks_count_dtype_and_shape() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = x.neg().unwrap();
    let compiled = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();
    let specs = input_specs(compiled.program()).unwrap();
    assert_eq!(
        specs,
        vec![TensorSpec {
            dtype: DType::F64,
            shape: vec![2, 3],
        }]
    );

    let good = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    validate_inputs_against_specs(&specs, &[&good]).unwrap();

    let err = validate_inputs_against_specs(&specs, &[]).unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message } if message.contains("expected 1 inputs, got 0")
    ));

    let wrong_dtype = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f32; 6]).unwrap();
    let err = validate_inputs_against_specs(&specs, &[&wrong_dtype]).unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message } if message.contains("expected dtype F64, got F32")
    ));

    let wrong_shape = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64; 6]).unwrap();
    let err = validate_inputs_against_specs(&specs, &[&wrong_shape]).unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidProgram { ref message } if message.contains("expected shape [2, 3], got [3, 2]")
    ));
}
