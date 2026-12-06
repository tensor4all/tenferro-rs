//! Error-path tests for graph input binding.
//!
//! One test per Error variant introduced by the placeholder binding API.

use crate::support;
use support::{cpu_runtime, run_compiled_one, RunTraced};
use tenferro_runtime::error::Error;
use tenferro_runtime::{GraphCompiler, Tensor, TraceContext};
use tenferro_tensor::DType;

#[test]
fn unexpected_binding_for_data_carrying_leaf() {
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let y = x.clone();

    let engine = cpu_runtime();
    let extra = Tensor::from_vec_col_major(vec![2], vec![9.0_f64, 9.0]).unwrap();
    let err = y
        .run_with_inputs_auto(&engine, &[(&x, &extra)])
        .expect_err("binding a non-placeholder must fail");

    assert!(
        matches!(err, Error::UnexpectedBinding { binding_index: 0 }),
        "got {err:?}"
    );
}

#[test]
fn unbound_placeholder() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = x.clone();

    let engine = cpu_runtime();
    let err = y
        .run_with_inputs_auto(&engine, &[])
        .expect_err("unbound placeholder must fail");

    assert!(
        matches!(err, Error::UnboundPlaceholder { .. }),
        "got {err:?}"
    );
}

#[test]
fn duplicate_binding() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = x.clone();

    let bound = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let engine = cpu_runtime();
    let err = y
        .run_with_inputs_auto(&engine, &[(&x, &bound), (&x, &bound)])
        .expect_err("duplicate binding must fail");

    assert!(matches!(err, Error::DuplicateBinding { .. }), "got {err:?}");
}

#[test]
fn placeholder_dtype_mismatch() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = x.clone();

    let wrong_dtype = Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0]).unwrap();
    let engine = cpu_runtime();
    let err = y
        .run_with_inputs_auto(&engine, &[(&x, &wrong_dtype)])
        .expect_err("dtype mismatch must fail");

    assert!(
        matches!(
            err,
            Error::PlaceholderDtypeMismatch {
                expected: DType::F64,
                actual: DType::F32
            }
        ),
        "got {err:?}"
    );
}

#[test]
fn placeholder_shape_mismatch_for_concrete_shape_placeholder() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = x.clone();

    let wrong_shape = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64; 6]).unwrap();
    let engine = cpu_runtime();
    let err = y
        .run_with_inputs_auto(&engine, &[(&x, &wrong_shape)])
        .expect_err("shape mismatch must fail");

    match err {
        Error::PlaceholderShapeMismatch { expected, actual } => {
            assert_eq!(expected, vec![2, 3]);
            assert_eq!(actual, vec![3, 2]);
        }
        other => panic!("expected PlaceholderShapeMismatch, got {other:?}"),
    }
}

#[test]
fn placeholder_rank_mismatch_for_symbolic_shape_placeholder() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 2).unwrap();
    let y = x.clone();

    let wrong_rank = Tensor::from_vec_col_major(vec![4], vec![1.0_f64; 4]).unwrap();
    let engine = cpu_runtime();
    let err = y
        .run_with_inputs_auto(&engine, &[(&x, &wrong_rank)])
        .expect_err("rank mismatch must fail");

    assert!(
        matches!(
            err,
            Error::PlaceholderRankMismatch {
                expected: 2,
                actual: 1
            }
        ),
        "got {err:?}"
    );
}

#[test]
fn symbolic_shape_placeholder_accepts_any_shape_of_matching_rank() {
    let trace = TraceContext::new();
    // Sanity check that with the right rank + dtype, binding succeeds.
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = x.clone();

    let engine = cpu_runtime();
    let bound = Tensor::from_vec_col_major(vec![7], vec![1.0_f64; 7]).unwrap();
    let out = y
        .run_with_inputs_auto(&engine, &[(&x, &bound)])
        .expect("rank-only placeholder accepts arbitrary shape of that rank");
    assert_eq!(out.shape(), &[7]);
}

#[test]
fn runtime_run_compiled_validates_and_uses_bound_tensors() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = (&x + &x).unwrap();
    let bound = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();

    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&y], &[&x])
        .expect("symbolic placeholder binding should compile");
    assert_eq!(program.output_count(), 1);

    let executor = cpu_runtime();
    let out = run_compiled_one(&executor, &program, &[&bound]).unwrap();
    assert_eq!(out.shape(), &[2]);
    assert_eq!(out.as_slice::<f64>().unwrap(), &[2.0, 4.0]);

    let err = run_compiled_one(&executor, &program, &[]).unwrap_err();
    assert!(matches!(err, Error::UnboundPlaceholder { .. }));

    let err = run_compiled_one(&executor, &program, &[&bound, &bound]).unwrap_err();
    assert!(matches!(err, Error::GraphInputCountMismatch { .. }));
}

#[test]
fn compile_validates_declared_inputs_without_tensor_values() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = (&x + &x).unwrap();

    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&y], &[&x])
        .expect("symbolic placeholder should compile");
    assert_eq!(program.output_count(), 1);

    let data_leaf = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let err = compiler.compile(&[&data_leaf], &[&data_leaf]).unwrap_err();
    assert!(matches!(err, Error::UnexpectedBinding { binding_index: 0 }));

    let err = compiler.compile(&[&y], &[&x, &x]).unwrap_err();
    assert!(matches!(err, Error::DuplicateBinding { .. }));

    // An empty `inputs` is automatic: the live placeholder becomes a program
    // input that the caller supplies at prepare time.
    let program = compiler.compile(&[&y], &[]).unwrap();
    assert_eq!(program.input_count(), 1);
}
