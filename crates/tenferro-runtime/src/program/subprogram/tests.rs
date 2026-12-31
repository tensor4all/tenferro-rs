use std::sync::Arc;

use tenferro_ops::dim_expr::DimExpr;
use tenferro_tensor::{DType, Tensor};

use super::{Subprogram, SubprogramCall};
use crate::program::{
    CoreSemanticOp, FrozenProgram, ProgramBuildError, ProgramImport, ProgramInputSpec,
    ProgramValueMetadata, SemanticProgramBuilder, SubprogramCallError,
};
use crate::TraceContext;

fn square() -> Subprogram {
    TraceContext::record(&[(DType::F64, 1)], |_, p| Ok(vec![p[0].mul(&p[0])?]))
        .unwrap()
        .subprogram()
        .clone()
}

fn cube() -> Subprogram {
    TraceContext::record(&[(DType::F64, 1)], |_, p| {
        Ok(vec![p[0].mul(&p[0])?.mul(&p[0])?])
    })
    .unwrap()
    .subprogram()
    .clone()
}

/// Callee input metadata naming the carrying operation's own input 0.
fn local_meta() -> Box<[ProgramValueMetadata]> {
    Box::new([ProgramValueMetadata::new(
        DType::F64,
        [DimExpr::InputDim {
            input_idx: 0,
            axis: 0,
        }],
    )])
}

/// `neg(x)` over a length-3 input, the `neg` carrying `calls`.
fn outer_with(calls: Vec<SubprogramCall>) -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let x = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
        .unwrap();
    let y = builder.add_op(CoreSemanticOp::Neg, &[x]).unwrap()[0];
    builder.attach_subprograms_to_last_operation_for_test(calls);
    builder.finish(&[y]).unwrap()
}

fn call(program: Subprogram) -> SubprogramCall {
    SubprogramCall::new(program, local_meta(), local_meta())
}

fn assert_same(left: &FrozenProgram, right: &FrozenProgram) {
    assert_eq!(
        left.program.semantic_fingerprint(),
        right.program.semantic_fingerprint()
    );
    assert!(left.program.semantic_eq(&right.program));
}

fn assert_distinct(left: &FrozenProgram, right: &FrozenProgram) {
    assert_ne!(
        left.program.semantic_fingerprint(),
        right.program.semantic_fingerprint()
    );
    assert!(!left.program.semantic_eq(&right.program));
}

#[test]
fn outer_programs_that_differ_only_in_a_callee_are_distinct() {
    assert_distinct(
        &outer_with(vec![call(square())]),
        &outer_with(vec![call(cube())]),
    );
}

#[test]
fn equal_callees_from_separate_recordings_give_equal_outer_programs() {
    let first = square();
    let second = square();
    assert!(!std::ptr::eq(first.program(), second.program()));
    assert_same(
        &outer_with(vec![call(first)]),
        &outer_with(vec![call(second)]),
    );
}

#[test]
fn call_count_order_and_call_site_metadata_are_part_of_the_identity() {
    let none = outer_with(Vec::new());
    let one = outer_with(vec![call(square())]);
    assert_distinct(&none, &one);

    let square_then_cube = outer_with(vec![call(square()), call(cube())]);
    let cube_then_square = outer_with(vec![call(cube()), call(square())]);
    assert_distinct(&square_then_cube, &cube_then_square);

    let concrete_meta = outer_with(vec![SubprogramCall::new(
        square(),
        Box::new([ProgramValueMetadata::new(DType::F64, [DimExpr::Const(3)])]),
        local_meta(),
    )]);
    assert_distinct(&one, &concrete_meta);
}

#[test]
fn the_parameter_split_is_part_of_subprogram_identity() {
    let recorded = TraceContext::record(&[(DType::F64, 1)], |trace, p| {
        let w = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
        Ok(vec![p[0].mul(&w)?])
    })
    .unwrap();
    let as_recorded = recorded.subprogram().clone();
    let all_parameters = Subprogram::new(Arc::clone(&as_recorded.program), 2);
    assert_eq!(as_recorded.capture_count(), 1);
    assert_eq!(all_parameters.capture_count(), 0);
    assert_ne!(as_recorded, all_parameters);
    // Same program allocation, so only the split tells them apart; the
    // sub-program fingerprint must see it.
    assert_eq!(
        as_recorded.program().semantic_fingerprint(),
        all_parameters.program().semantic_fingerprint()
    );
    assert_ne!(
        as_recorded.semantic_fingerprint(),
        all_parameters.semantic_fingerprint()
    );
    assert_distinct(
        &outer_with(vec![call(as_recorded)]),
        &outer_with(vec![call(all_parameters)]),
    );
}

#[test]
fn calls_survive_snapshot_and_import() {
    let mut builder = SemanticProgramBuilder::new();
    let x = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
        .unwrap();
    // A dead operation forces the snapshot to rebuild rather than copy.
    builder.add_op(CoreSemanticOp::Exp, &[x]).unwrap();
    let y = builder.add_op(CoreSemanticOp::Neg, &[x]).unwrap()[0];
    builder.attach_subprograms_to_last_operation_for_test(vec![call(square())]);
    let (snapshot, _) = builder.snapshot_pruned(&[y]).unwrap();
    let expected = outer_with(vec![call(square())]);
    assert_same(&snapshot, &expected);

    let mut destination = SemanticProgramBuilder::new();
    let imported = destination
        .import(ProgramImport {
            program: snapshot.program.as_ref(),
            bindings: None,
            roots: snapshot.program.outputs(),
            input_map: &[],
        })
        .unwrap();
    let roundtrip = destination.finish(imported.roots()).unwrap();
    assert_same(&roundtrip, &expected);
}

#[test]
fn retained_bytes_account_for_call_site_metadata_and_the_callee() {
    let none = outer_with(Vec::new())
        .program
        .logical_retained_bytes()
        .unwrap();
    let small = outer_with(vec![call(square())])
        .program
        .logical_retained_bytes()
        .unwrap();
    let large_callee = TraceContext::record(&[(DType::F64, 1)], |_, p| {
        let mut value = p[0].clone();
        for _ in 0..16 {
            value = value.mul(&p[0])?.exp()?;
        }
        Ok(vec![value])
    })
    .unwrap()
    .subprogram()
    .clone();
    let callee_bytes = large_callee.program().logical_retained_bytes().unwrap();
    let large = outer_with(vec![call(large_callee)])
        .program
        .logical_retained_bytes()
        .unwrap();
    assert!(small > none);
    // Same call-site metadata; the difference is the callee.
    assert!(large > small);
    assert!(large >= none + callee_bytes);
}

#[test]
fn subprogram_debug_is_a_summary() {
    let rendered = format!("{:?}", square());
    assert!(rendered.starts_with("Subprogram"));
    assert!(rendered.contains("parameters: 1"));
    assert!(rendered.contains("captures: 0"));
    assert!(rendered.contains("operations: 1"));
}

#[test]
fn closing_a_program_moves_bound_inputs_behind_the_parameters() {
    let symbolic = |input_idx| [DimExpr::InputDim { input_idx, axis: 0 }];
    let mut builder = SemanticProgramBuilder::new();
    let weight = builder
        .input(ProgramInputSpec::new(DType::F64, symbolic(0)))
        .unwrap();
    let unused = builder
        .input(ProgramInputSpec::new(DType::F32, symbolic(1)))
        .unwrap();
    let x = builder
        .input(ProgramInputSpec::new(DType::F64, symbolic(2)))
        .unwrap();
    let tensor = Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 7.0]).unwrap();
    builder.bind_input(weight, tensor).unwrap();
    let y = builder.add_op(CoreSemanticOp::Mul, &[x, weight]).unwrap()[0];
    let closed = Subprogram::close(builder.finish(&[y]).unwrap()).unwrap();

    // The unused input is part of the signature, so it stays a parameter.
    let subprogram = closed.subprogram();
    assert_eq!(subprogram.parameter_count(), 2);
    let program = subprogram.program();
    let inputs: Vec<_> = program
        .inputs()
        .iter()
        .map(|&input| program.value_metadata(input).unwrap().clone())
        .collect();
    assert_eq!(
        inputs,
        [
            ProgramValueMetadata::new(DType::F32, symbolic(0)),
            ProgramValueMetadata::new(DType::F64, symbolic(1)),
            ProgramValueMetadata::new(DType::F64, symbolic(2)),
        ]
    );
    let captures: Vec<_> = closed
        .captures()
        .map(|capture| capture.shape().to_vec())
        .collect();
    assert_eq!(captures, [vec![2]]);
    let _ = unused;
}

#[test]
fn inlining_reuses_the_destination_values_and_checks_them() {
    let mut builder = SemanticProgramBuilder::new();
    let mut input = |dtype, extents: &[usize]| {
        let extents: Vec<_> = extents.iter().map(|&extent| extent.into()).collect();
        builder
            .input(ProgramInputSpec::new(dtype, extents))
            .unwrap()
    };
    let x = input(DType::F64, &[3]);
    let single = input(DType::F32, &[3]);
    let square_matrix = input(DType::F64, &[3, 3]);

    let y = builder.inline(&cube(), &[x]).unwrap()[0];
    assert_eq!(builder.operation_count(), 2);
    assert_eq!(
        builder.value_metadata(y).unwrap(),
        builder.value_metadata(x).unwrap()
    );

    assert!(matches!(
        builder.inline(&square(), &[]),
        Err(ProgramBuildError::Arity {
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        builder.inline(&square(), &[single]),
        Err(ProgramBuildError::Subprogram(SubprogramCallError::DType {
            input: 0,
            ..
        }))
    ));
    assert!(matches!(
        builder.inline(&square(), &[square_matrix]),
        Err(ProgramBuildError::Subprogram(SubprogramCallError::Rank {
            expected: 1,
            actual: 2,
            ..
        }))
    ));
    let fixed = Subprogram::close(outer_with(Vec::new())).unwrap();
    let mut other = SemanticProgramBuilder::new();
    let longer = other
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(4)]))
        .unwrap();
    assert!(matches!(
        other.inline(fixed.subprogram(), &[longer]),
        Err(ProgramBuildError::Subprogram(SubprogramCallError::Extent {
            expected: 3,
            actual: 4,
            ..
        }))
    ));
    assert!(matches!(
        other.inline(&square(), &[x]),
        Err(ProgramBuildError::ForeignValue)
    ));
    // A refused program leaves the builder unchanged.
    assert_eq!(builder.operation_count(), 2);
}
