use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use tenferro_ad::extension::ExtensionOp;
use tenferro_ad::semantic_extension::{AdValue, ResidualSpec, SemanticLinearTransposeRule};
use tenferro_runtime::extension::ExtensionShapeContext;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, SemanticOpRef, SemanticProgramBuilder,
};
use tenferro_runtime::{DimExpr, SymDim};
use tenferro_tensor::DType;

use super::*;
use crate::flags::Uplo;
use crate::options::{
    EighBatchPolicy, EighDriver, EighGauge, QrGauge, SvdDriver, SvdGauge,
    DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
};

#[derive(Debug)]
struct ForeignExtensionOp;

impl ExtensionOp for ForeignExtensionOp {
    fn family_id(&self) -> &'static str {
        "test.foreign.v1"
    }

    fn payload_hash(&self, _hasher: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(Self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

fn fragment_input(builder: &mut SemanticProgramBuilder, shape: &[usize]) -> ProgramValue {
    let spec = ProgramInputSpec::new(DType::F64, DimExpr::from_concrete(shape));
    builder.input(spec).unwrap()
}

fn linear_fragment(op: StdTensorOp, arity: usize) -> (SemanticLinearFragmentBuilder, LocalValueId) {
    let mut fragment = SemanticLinearFragmentBuilder::with_seed_count(arity);
    let output = fragment.add_operation(
        op,
        (0..arity).map(ValueRef::Local).collect(),
        OperationRole::Linearized {
            active_mask: vec![true; arity],
        },
    )[0];
    (fragment, output)
}

fn fragment_shape(op: StdTensorOp, inputs: &[&[usize]]) -> Option<Vec<usize>> {
    let mut builder = SemanticProgramBuilder::new();
    let sources: Vec<_> = inputs
        .iter()
        .map(|shape| fragment_input(&mut builder, shape))
        .collect();
    let (fragment, output) = linear_fragment(op, inputs.len());
    let shape = semantic_linear_fragment_local_shape(
        &fragment,
        output,
        &HashMap::new(),
        &ShapeSources::from_values(sources),
        &builder,
        SemanticAdRuleRole::LinearTranspose,
        &mut HashMap::new(),
    )
    .unwrap()?;
    Some(DimExpr::eval_all(&shape, inputs).unwrap())
}

#[test]
fn fragment_embed_diag_copies_the_input_axis_before_insertion() {
    let embed =
        |axis_a, axis_b| fragment_shape(StdTensorOp::EmbedDiag { axis_a, axis_b }, &[&[3, 5]]);
    assert_eq!(embed(1, 0), Some(vec![5, 3, 5]));
    assert_eq!(embed(0, 0), Some(vec![3, 3, 5]));
    assert_eq!(embed(0, 2), Some(vec![3, 5, 3]));
    assert_eq!(embed(2, 0), None);
    assert_eq!(embed(0, 3), None);
}

#[test]
fn fragment_shapes_reject_inconsistent_ranks_and_batch_axes() {
    let dot = |rhs: &[usize], lhs_batch: &[usize], rhs_batch: &[usize]| {
        fragment_shape(
            StdTensorOp::DotGeneral {
                config: tenferro_tensor::DotGeneralConfig {
                    lhs_contracting_dims: [1].as_slice().into(),
                    rhs_contracting_dims: [0].as_slice().into(),
                    lhs_batch_dims: lhs_batch.into(),
                    rhs_batch_dims: rhs_batch.into(),
                },
            },
            &[&[3, 5, 2], rhs],
        )
    };
    assert_eq!(dot(&[5, 4, 2], &[2], &[2]), Some(vec![3, 4, 2]));
    assert_eq!(dot(&[5, 4], &[2], &[2]), None);
    assert_eq!(dot(&[5, 4, 2], &[2], &[]), None);
    assert_eq!(dot(&[5, 4, 2], &[], &[]), None);
    for (limits, strides) in [(vec![], vec![1]), (vec![3], vec![])] {
        let slice = StdTensorOp::Slice(SliceConfig {
            starts: vec![0],
            limits,
            strides,
        });
        assert_eq!(fragment_shape(slice, &[&[3]]), None);
    }
    let slice = StdTensorOp::Slice(SliceConfig {
        starts: vec![0],
        limits: vec![3],
        strides: vec![1],
    });
    assert_eq!(fragment_shape(slice, &[&[3, 5]]), None);
    let concat = StdTensorOp::Concatenate {
        axis: 0,
        input_count: 2,
    };
    assert_eq!(fragment_shape(concat, &[&[3, 5], &[2]]), None);
}

#[test]
fn fragment_pad_rejects_invalid_ranks_extents_and_overflow() {
    for (edge_padding_low, edge_padding_high, interior_padding) in [
        (vec![], vec![0], vec![0]),
        (vec![0], vec![], vec![0]),
        (vec![0], vec![0], vec![]),
        (vec![0], vec![0], vec![-1]),
        (vec![-4], vec![0], vec![0]),
        (vec![i64::MAX], vec![1], vec![0]),
        (vec![0], vec![0], vec![i64::MAX]),
    ] {
        let op = StdTensorOp::Pad(PadConfig {
            edge_padding_low,
            edge_padding_high,
            interior_padding,
        });
        assert_eq!(fragment_shape(op, &[&[3]]), None);
    }
}

#[test]
fn fragment_pad_applies_signed_edges_after_symbolic_stretching() {
    let config = PadConfig {
        edge_padding_low: vec![1, -2, -3],
        edge_padding_high: vec![2, 1, 1],
        interior_padding: vec![0, 0, 2],
    };
    let shape = infer_pad_fragment_shape(&DimExpr::input_shape(0, 3), &config)
        .expect("valid symbolic padding must produce a fragment shape");
    assert_eq!(DimExpr::eval_all(&shape, &[&[3, 5, 4]]), Ok(vec![6, 4, 8]));
    assert_eq!(DimExpr::eval_all(&shape, &[&[0, 1, 2]]), Ok(vec![3, 0, 2]));
}

fn pad_transpose(input: &[usize], config: PadConfig, expected: &[usize]) -> FrozenProgram {
    let op = StdTensorOp::Pad(config);
    let padded = fragment_shape(op.clone(), &[input]).unwrap();
    assert_eq!(padded, expected);

    let mut builder = SemanticProgramBuilder::new();
    let source = fragment_input(&mut builder, input);
    let cotangent = fragment_input(&mut builder, &padded);
    let (fragment, output) = linear_fragment(op, 1);
    let gradient = fragment
        .transpose_linear_fragment(
            &[Some(output)],
            &[AdValue::Value(cotangent)],
            &[true],
            &HashMap::new(),
            &ShapeSources::from_values(vec![source]),
            &mut builder,
        )
        .unwrap()[0]
        .value()
        .unwrap();
    builder.finish(&[gradient]).unwrap()
}

#[test]
fn positive_pad_transposes_to_a_single_strided_slice() {
    let config = PadConfig {
        edge_padding_low: vec![2],
        edge_padding_high: vec![1],
        interior_padding: vec![1],
    };
    let frozen = pad_transpose(&[3], config, &[8]);
    let mut ops = frozen.program.operations();
    assert_eq!(ops.len(), 1);
    let SemanticOpRef::Core(CoreSemanticOp::Slice(slice)) = ops.next().unwrap().op() else {
        panic!("positive padding needs only a slice");
    };
    assert_eq!(slice.starts, [2]);
    assert_eq!(slice.limits, [7]);
    assert_eq!(slice.strides, [2]);
}

#[test]
fn cropped_pad_transpose_restores_missing_entries_and_handles_empty_axes() {
    // Cropping through gaps, empty input, fully cropped input.
    let config = PadConfig {
        edge_padding_low: vec![-1, 1, -2],
        edge_padding_high: vec![-2, 2, 0],
        interior_padding: vec![2, 3, 0],
    };
    let frozen = pad_transpose(&[5, 0, 2], config, &[10, 3, 0]);
    let mut ops = frozen.program.operations().map(|op| op.op());
    let Some(SemanticOpRef::Core(CoreSemanticOp::Slice(slice))) = ops.next() else {
        panic!("pad transpose must select surviving cotangents");
    };
    assert_eq!(slice.starts, [2, 1, 0]);
    assert_eq!(slice.limits, [9, 1, 0]);
    assert_eq!(slice.strides, [3, 4, 1]);
    let Some(SemanticOpRef::Core(CoreSemanticOp::Pad(restore))) = ops.next() else {
        panic!("cropped primal entries must receive zero cotangents");
    };
    assert_eq!(restore.edge_padding_low, [1, 0, 2]);
    assert_eq!(restore.edge_padding_high, [1, 0, 0]);
    assert_eq!(restore.interior_padding, [0; 3]);
    assert!(ops.next().is_none());
}

#[test]
fn recorded_broadcast_prefers_primal_shape_source_over_rank_compatible_data_input() {
    let mut builder = SemanticProgramBuilder::new();
    let _row_anchor = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
        .unwrap();
    let _col_anchor = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(2)]))
        .unwrap();
    let matrix = builder
        .input(ProgramInputSpec::new(
            DType::F64,
            [
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                },
                DimExpr::InputDim {
                    input_idx: 1,
                    axis: 0,
                },
            ],
        ))
        .unwrap();
    let vector = builder
        .input(ProgramInputSpec::new(
            DType::F64,
            [DimExpr::Min(
                Box::new(DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                }),
                Box::new(DimExpr::InputDim {
                    input_idx: 1,
                    axis: 0,
                }),
            )],
        ))
        .unwrap();

    let shape_sources = ShapeSources::from_values(vec![matrix]);
    let (operation, inputs) = localize_shape_expressions(
        CoreSemanticOp::BroadcastInDim {
            shape: vec![
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                },
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 1,
                },
            ],
            dims: vec![1],
        },
        &[vector],
        &shape_sources,
        &builder,
        SemanticAdRuleRole::Linearize,
    )
    .unwrap();

    assert_eq!(inputs, vec![vector, matrix]);
    assert_eq!(
        operation,
        CoreSemanticOp::BroadcastInDim {
            shape: vec![
                DimExpr::InputDim {
                    input_idx: 1,
                    axis: 0,
                },
                DimExpr::InputDim {
                    input_idx: 1,
                    axis: 1,
                },
            ],
            dims: vec![1],
        }
    );
}

#[test]
fn linalg_residual_mask_declares_all_inputs_and_outputs() {
    // Family-level fallback remains conservative across all operands when no
    // concrete payload is inspected.
    let mask = LinalgAdRule.residual_mask();
    assert!(mask.declares_input(0));
    assert!(mask.declares_input(1));
    assert!(mask.declares_output(0));
    assert!(mask.declares_output(1));
    assert!(mask.declares_output(2));
    assert_eq!(
        LinalgAdRule.residual_mask_for_op(&ForeignExtensionOp),
        mask,
        "non-linalg payload must fall back to the conservative family residual mask"
    );
}

fn expected_mask_for_variant(op: LinalgOp) -> ResidualSpec {
    match op {
        LinalgOp::Cholesky => ResidualSpec::output(0),
        LinalgOp::Lu => ResidualSpec::output(0).with_output(1).with_output(2),
        LinalgOp::LuFactor => ResidualSpec::none(),
        LinalgOp::LuSolvePrepared { .. } => ResidualSpec::input(0)
            .with_input(1)
            .with_input(2)
            .with_output(0),
        LinalgOp::SignDetFromLuFactor => ResidualSpec::input(0).with_output(0),
        LinalgOp::LogAbsDetFromLuFactor => ResidualSpec::input(0),
        LinalgOp::FullPivLu => ResidualSpec::output(0)
            .with_output(1)
            .with_output(2)
            .with_output(3),
        LinalgOp::FullPivLuSolve { .. } | LinalgOp::Solve => ResidualSpec::input(0).with_output(0),
        LinalgOp::LuFactorSolve => ResidualSpec::input(0)
            .with_output(0)
            .with_output(1)
            .with_output(2),
        LinalgOp::Svd { .. } => ResidualSpec::output(0).with_output(1).with_output(2),
        LinalgOp::SvdFull => ResidualSpec::none(),
        LinalgOp::SvdVals { .. } => ResidualSpec::input(0),
        LinalgOp::Qr { .. } => ResidualSpec::output(0).with_output(1),
        LinalgOp::RankRevealingQr { .. } => ResidualSpec::none(),
        LinalgOp::HouseholderQrFactor => ResidualSpec::none(),
        LinalgOp::HouseholderQrFromFactors => ResidualSpec::input(0).with_input(1),
        LinalgOp::HouseholderQrAppend => ResidualSpec::input(0).with_input(2),
        LinalgOp::HouseholderQrR { .. } => ResidualSpec::input(0).with_input(1).with_output(0),
        LinalgOp::HouseholderQrQColumns { .. } => ResidualSpec::input(0).with_input(1),
        LinalgOp::HouseholderQrThinQ { .. } => ResidualSpec::none(),
        LinalgOp::HouseholderQrAppendTangent => ResidualSpec::input(2).with_input(3),
        LinalgOp::HouseholderQrSplitTangent { .. } => ResidualSpec::none(),
        LinalgOp::Eigh { .. } => ResidualSpec::output(0).with_output(1),
        LinalgOp::EighVals { .. } => ResidualSpec::input(0),
        LinalgOp::Eig { .. } => ResidualSpec::output(1),
        LinalgOp::EigVals { .. } => ResidualSpec::input(0),
        LinalgOp::TriangularSolve { .. } => ResidualSpec::input(0).with_output(0),
    }
}

#[test]
fn residual_mask_for_op_matches_every_linalg_op_variant() {
    let variants = [
        LinalgOp::Cholesky,
        LinalgOp::Lu,
        LinalgOp::LuFactor,
        LinalgOp::LuSolvePrepared {
            transpose_a: false,
            conjugate_a: false,
        },
        LinalgOp::SignDetFromLuFactor,
        LinalgOp::LogAbsDetFromLuFactor,
        LinalgOp::FullPivLu,
        LinalgOp::FullPivLuSolve { transpose_a: false },
        LinalgOp::FullPivLuSolve { transpose_a: true },
        LinalgOp::Solve,
        LinalgOp::LuFactorSolve,
        LinalgOp::Svd {
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            gauge: SvdGauge::Raw,
            driver: SvdDriver::Auto,
        },
        LinalgOp::SvdFull,
        LinalgOp::SvdVals {
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            driver: SvdDriver::Auto,
        },
        LinalgOp::Qr {
            gauge: QrGauge::Raw,
        },
        LinalgOp::RankRevealingQr {
            gauge: QrGauge::Raw,
            rtol: 1e-12,
            atol: 0.0,
        },
        LinalgOp::HouseholderQrFactor,
        LinalgOp::HouseholderQrFromFactors,
        LinalgOp::HouseholderQrAppend,
        LinalgOp::HouseholderQrR {
            gauge: QrGauge::Raw,
        },
        LinalgOp::HouseholderQrQColumns {
            start: 0,
            end: 2,
            gauge: QrGauge::Raw,
        },
        LinalgOp::HouseholderQrThinQ {
            gauge: QrGauge::Raw,
        },
        LinalgOp::HouseholderQrAppendTangent,
        LinalgOp::HouseholderQrSplitTangent { right: false },
        LinalgOp::Eigh {
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            gauge: EighGauge::Raw,
            driver: EighDriver::Auto,
            batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
            uplo: Uplo::Lower,
        },
        LinalgOp::EighVals {
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            driver: EighDriver::Auto,
        },
        LinalgOp::Eig {
            input_dtype: DType::F64,
        },
        LinalgOp::EigVals {
            input_dtype: DType::F64,
        },
        LinalgOp::TriangularSolve {
            left_side: true,
            lower: true,
            transpose_a: false,
            unit_diagonal: false,
        },
    ];

    for variant in variants {
        let ext = LinalgExtensionOp::new(variant);
        let actual = LinalgAdRule.residual_mask_for_op(&ext);
        let expected = expected_mask_for_variant(variant);
        assert_eq!(
            actual, expected,
            "per-op residual mask mismatch for {variant:?}"
        );
    }

    // Explicitly verify primal input 0 is dropped for factor-only decompositions.
    for factor_only in [
        LinalgOp::Cholesky,
        LinalgOp::Lu,
        LinalgOp::FullPivLu,
        LinalgOp::Svd {
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            gauge: SvdGauge::Raw,
            driver: SvdDriver::Auto,
        },
        LinalgOp::Qr {
            gauge: QrGauge::Raw,
        },
        LinalgOp::Eigh {
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            gauge: EighGauge::Raw,
            driver: EighDriver::Auto,
            batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
            uplo: Uplo::Lower,
        },
        LinalgOp::Eig {
            input_dtype: DType::F64,
        },
    ] {
        let mask = LinalgAdRule.residual_mask_for_op(&LinalgExtensionOp::new(factor_only));
        assert!(
            !mask.declares_input(0),
            "decomposition {factor_only:?} must not retain primal input A in its residual mask"
        );
    }
}

fn verify_transpose_never_references_undeclared_primals(
    name: &str,
    op: LinalgOp,
    input_specs: Vec<ProgramInputSpec>,
    active_inputs: Vec<bool>,
    active_outputs: Vec<bool>,
) {
    let rules = semantic_ad_rules().unwrap();
    let ext = Arc::new(LinalgExtensionOp::new(op));
    let mask = LinalgAdRule.residual_mask_for_op(ext.as_ref());

    let mut source = SemanticProgramBuilder::new();
    let source_inputs: Vec<_> = input_specs
        .iter()
        .cloned()
        .map(|spec| source.input(spec).unwrap())
        .collect();
    let source_outputs = source.add_extension(ext.clone(), &source_inputs).unwrap();
    let output_specs: Vec<_> = source_outputs
        .iter()
        .map(|&v| {
            let meta = source.value_metadata(v).unwrap();
            let dims: Vec<_> = meta
                .shape()
                .iter()
                .map(|extent| match extent {
                    ShapeExtent::Exact(dim) => dim.clone(),
                    other => {
                        panic!("test linalg output must carry an exact dim expr, got {other:?}")
                    }
                })
                .collect();
            ProgramInputSpec::new(meta.dtype(), dims)
        })
        .collect();
    let frozen_source = source.finish(&source_outputs).unwrap();
    let operation = frozen_source.program.operations().next().unwrap();

    // Build an isolated transpose program whose inputs are primal_inputs,
    // primal_outputs, and output cotangents. The primal op itself is NOT
    // present, so any operation in this program that mentions an undeclared
    // primal input or output would prove an undeclared residual leak.
    let mut transpose_builder = SemanticProgramBuilder::new();
    let primal_inputs: Vec<_> = input_specs
        .into_iter()
        .map(|spec| transpose_builder.input(spec).unwrap())
        .collect();
    let primal_outputs: Vec<_> = output_specs
        .iter()
        .cloned()
        .map(|spec| transpose_builder.input(spec).unwrap())
        .collect();
    let cotangent_outputs: Vec<_> = output_specs
        .into_iter()
        .zip(active_outputs)
        .map(|(spec, active)| {
            if active {
                AdValue::Value(transpose_builder.input(spec).unwrap())
            } else {
                AdValue::Absent
            }
        })
        .collect();

    let cotangent_inputs = rules
        .linear_transpose_operation(
            operation,
            &primal_inputs,
            &primal_outputs,
            &cotangent_outputs,
            &active_inputs,
            &[],
            &mut transpose_builder,
        )
        .unwrap_or_else(|error| {
            panic!("{name}: linear_transpose_operation failed under per-op mask {mask:?}: {error}")
        });

    let live_outputs: Vec<_> = cotangent_inputs
        .iter()
        .copied()
        .filter_map(AdValue::value)
        .collect();
    assert!(
        !live_outputs.is_empty(),
        "{name}: expected at least one non-absent input cotangent"
    );
    let frozen_transpose = transpose_builder.finish(&live_outputs).unwrap();

    let undeclared_inputs: Vec<_> = primal_inputs
        .iter()
        .enumerate()
        .filter(|(idx, _)| !mask.declares_input(*idx))
        .map(|(idx, &val)| (idx, val))
        .collect();
    let undeclared_outputs: Vec<_> = primal_outputs
        .iter()
        .enumerate()
        .filter(|(idx, _)| !mask.declares_output(*idx))
        .map(|(idx, &val)| (idx, val))
        .collect();

    for emitted in frozen_transpose.program.operations() {
        for operand in emitted.inputs() {
            for &(idx, value) in &undeclared_inputs {
                assert_ne!(
                    *operand,
                    value,
                    "{name}: transpose emitted {:?} referencing undeclared primal input {idx}",
                    emitted.op()
                );
            }
            for &(idx, value) in &undeclared_outputs {
                assert_ne!(
                    *operand,
                    value,
                    "{name}: transpose emitted {:?} referencing undeclared primal output {idx}",
                    emitted.op()
                );
            }
        }
    }
}

#[test]
fn semantic_linear_transpose_never_references_undeclared_primals_concrete_and_symbolic() {
    let sq = |dtype| ProgramInputSpec::new(dtype, [DimExpr::Const(3), DimExpr::Const(3)]);
    let tall = |dtype| ProgramInputSpec::new(dtype, [DimExpr::Const(4), DimExpr::Const(3)]);
    let wide = |dtype| ProgramInputSpec::new(dtype, [DimExpr::Const(3), DimExpr::Const(4)]);
    let sym_sq = |dtype| {
        ProgramInputSpec::new(
            dtype,
            [
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                },
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                },
            ],
        )
    };
    let sym_rect = |dtype| {
        ProgramInputSpec::new(
            dtype,
            [
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                },
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 1,
                },
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 2,
                },
            ],
        )
    };

    for dtype in [DType::F64, DType::C64] {
        // Decompositions that omit primal input A.
        verify_transpose_never_references_undeclared_primals(
            &format!("cholesky_concrete_{dtype:?}"),
            LinalgOp::Cholesky,
            vec![sq(dtype)],
            vec![true],
            vec![true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("cholesky_symbolic_{dtype:?}"),
            LinalgOp::Cholesky,
            vec![sym_sq(dtype)],
            vec![true],
            vec![true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("eigh_concrete_{dtype:?}"),
            LinalgOp::Eigh {
                derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
                gauge: EighGauge::Raw,
                driver: EighDriver::Auto,
                batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
                uplo: Uplo::Lower,
            },
            vec![sq(dtype)],
            vec![true],
            vec![true, true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("eigh_symbolic_{dtype:?}"),
            LinalgOp::Eigh {
                derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
                gauge: EighGauge::Raw,
                driver: EighDriver::Auto,
                batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
                uplo: Uplo::Lower,
            },
            vec![sym_sq(dtype)],
            vec![true],
            vec![true, true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("eig_concrete_{dtype:?}"),
            LinalgOp::Eig { input_dtype: dtype },
            vec![sq(dtype)],
            vec![true],
            vec![true, false],
        );
        for (tag, spec) in [
            ("tall", tall(dtype)),
            ("wide", wide(dtype)),
            ("symbolic_batched", sym_rect(dtype)),
        ] {
            verify_transpose_never_references_undeclared_primals(
                &format!("svd_{tag}_{dtype:?}"),
                LinalgOp::Svd {
                    derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
                    gauge: SvdGauge::Raw,
                    driver: SvdDriver::Auto,
                },
                vec![spec.clone()],
                vec![true],
                vec![true, true, true],
            );
            verify_transpose_never_references_undeclared_primals(
                &format!("qr_{tag}_{dtype:?}"),
                LinalgOp::Qr {
                    gauge: QrGauge::Raw,
                },
                vec![spec.clone()],
                vec![true],
                vec![true, true],
            );
            verify_transpose_never_references_undeclared_primals(
                &format!("lu_{tag}_{dtype:?}"),
                LinalgOp::Lu,
                vec![spec.clone()],
                vec![true],
                vec![false, true, true, false],
            );
            verify_transpose_never_references_undeclared_primals(
                &format!("full_piv_lu_{tag}_{dtype:?}"),
                LinalgOp::FullPivLu,
                vec![spec],
                vec![true],
                vec![false, true, true, false, false],
            );
        }

        // Solve family omitting RHS B.
        verify_transpose_never_references_undeclared_primals(
            &format!("triangular_solve_{dtype:?}"),
            LinalgOp::TriangularSolve {
                left_side: true,
                lower: true,
                transpose_a: false,
                unit_diagonal: false,
            },
            vec![sq(dtype), sq(dtype)],
            vec![true, true],
            vec![true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("solve_{dtype:?}"),
            LinalgOp::Solve,
            vec![sq(dtype), sq(dtype)],
            vec![true, true],
            vec![true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("full_piv_lu_solve_{dtype:?}"),
            LinalgOp::FullPivLuSolve { transpose_a: false },
            vec![sq(dtype), sq(dtype)],
            vec![true, true],
            vec![true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("lu_factor_solve_{dtype:?}"),
            LinalgOp::LuFactorSolve,
            vec![sq(dtype), sq(dtype)],
            vec![true, true],
            vec![true, false, false],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("lu_solve_prepared_{dtype:?}"),
            LinalgOp::LuSolvePrepared {
                transpose_a: false,
                conjugate_a: false,
            },
            vec![
                sq(dtype),
                sq(dtype),
                ProgramInputSpec::new(DType::I32, [DimExpr::Const(3)]),
                sq(dtype),
            ],
            vec![true, false, false, true],
            vec![true],
        );

        // Values-only ops omitting output 0.
        verify_transpose_never_references_undeclared_primals(
            &format!("svd_vals_{dtype:?}"),
            LinalgOp::SvdVals {
                derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
                driver: SvdDriver::Auto,
            },
            vec![tall(dtype)],
            vec![true],
            vec![true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("eigh_vals_{dtype:?}"),
            LinalgOp::EighVals {
                derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
                driver: EighDriver::Auto,
            },
            vec![sq(dtype)],
            vec![true],
            vec![true],
        );
        verify_transpose_never_references_undeclared_primals(
            &format!("eig_vals_{dtype:?}"),
            LinalgOp::EigVals { input_dtype: dtype },
            vec![sq(dtype)],
            vec![true],
            vec![true],
        );

        // Determinant helpers omitting packed_lu / parity / logabsdet.
        verify_transpose_never_references_undeclared_primals(
            &format!("logabsdet_from_lu_factor_{dtype:?}"),
            LinalgOp::LogAbsDetFromLuFactor,
            vec![sq(dtype), sq(dtype)],
            vec![true, false],
            vec![true],
        );
    }

    // Complex signdet uses input 0 and output 0, omitting packed_lu (1) and parity (2).
    verify_transpose_never_references_undeclared_primals(
        "signdet_from_lu_factor_C64",
        LinalgOp::SignDetFromLuFactor,
        vec![
            sq(DType::C64),
            sq(DType::C64),
            ProgramInputSpec::new(DType::F64, []),
        ],
        vec![true, false, false],
        vec![true],
    );

    // Householder QR family.
    verify_transpose_never_references_undeclared_primals(
        "householder_qr_factor",
        LinalgOp::HouseholderQrFactor,
        vec![tall(DType::F64)],
        vec![true],
        vec![true, false],
    );
    verify_transpose_never_references_undeclared_primals(
        "householder_qr_from_factors",
        LinalgOp::HouseholderQrFromFactors,
        vec![tall(DType::F64), sq(DType::F64)],
        vec![true, true],
        vec![true, false],
    );
    verify_transpose_never_references_undeclared_primals(
        "householder_qr_r",
        LinalgOp::HouseholderQrR {
            gauge: QrGauge::Raw,
        },
        vec![
            tall(DType::F64),
            ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]),
        ],
        vec![true, false],
        vec![true],
    );
    verify_transpose_never_references_undeclared_primals(
        "householder_qr_q_columns",
        LinalgOp::HouseholderQrQColumns {
            start: 0,
            end: 2,
            gauge: QrGauge::Raw,
        },
        vec![
            tall(DType::F64),
            ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]),
        ],
        vec![true, false],
        vec![true],
    );
}
