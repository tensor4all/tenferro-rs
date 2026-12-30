//! Reverse mode through values whose runtime extent is below its declared bound.

use num_complex::Complex64;
use tenferro_ad::AdContext;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, SemanticProgramBuilder,
};
use tenferro_runtime::GraphCompiler;
use tenferro_tensor::{DType, SliceConfig, Tensor};

use crate::support::{cpu_runtime, run_on_cpu};

#[derive(Clone, Copy, Debug)]
enum Chain {
    Neg,
    Exp,
    Conj,
    BroadcastMultiply,
    Reverse,
    ReduceRows,
    ReduceColumns,
    TransposeExp,
    ExpandBroadcast,
    BoundedSingletonBroadcast,
    NegBoundedSingletonBroadcast,
    NegBoundedSingletonMultiply,
    EqualBoundBroadcast,
    ReshapeFlatExp,
}

impl Chain {
    fn has_second_input(self) -> bool {
        matches!(
            self,
            Self::BroadcastMultiply | Self::NegBoundedSingletonMultiply
        )
    }

    fn rank(self, input_rank: usize) -> usize {
        match self {
            Self::ReduceRows | Self::ReduceColumns => input_rank - 1,
            Self::ReshapeFlatExp => 1,
            Self::ExpandBroadcast => input_rank + 1,
            _ => input_rank,
        }
    }
}

fn bounded_program(
    dtype: DType,
    shape: &[usize],
    axis: usize,
    size: usize,
    chain: Chain,
    dynamic: bool,
) -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let mut x = builder
        .input(ProgramInputSpec::new(
            dtype,
            shape.iter().copied().map(DimExpr::Const),
        ))
        .unwrap();
    let mut y = if chain.has_second_input() {
        let y_shape = match chain {
            Chain::BroadcastMultiply => vec![1, 1],
            Chain::NegBoundedSingletonMultiply => vec![4, 3],
            _ => unreachable!("only binary chains have a second input"),
        };
        Some(
            builder
                .input(ProgramInputSpec::new(
                    dtype,
                    y_shape.into_iter().map(DimExpr::Const),
                ))
                .unwrap(),
        )
    } else {
        None
    };
    let size_input = builder
        .input(ProgramInputSpec::new(DType::F64, Vec::<DimExpr>::new()))
        .unwrap();

    if dynamic {
        x = builder
            .add_op(CoreSemanticOp::DynamicTruncate { axis }, &[x, size_input])
            .unwrap()[0];
    } else {
        let mut limits = shape.to_vec();
        limits[axis] = size;
        x = builder
            .add_op(
                CoreSemanticOp::Slice(SliceConfig {
                    starts: vec![0; shape.len()],
                    limits,
                    strides: vec![1; shape.len()],
                }),
                &[x],
            )
            .unwrap()[0];
    }
    if matches!(chain, Chain::NegBoundedSingletonMultiply) {
        let second = y.expect("the binary singleton chain has a second input");
        y = Some(if dynamic {
            builder
                .add_op(
                    CoreSemanticOp::DynamicTruncate { axis: 0 },
                    &[second, size_input],
                )
                .unwrap()[0]
        } else {
            builder
                .add_op(
                    CoreSemanticOp::Slice(SliceConfig {
                        starts: vec![0, 0],
                        limits: vec![size, 3],
                        strides: vec![1, 1],
                    }),
                    &[second],
                )
                .unwrap()[0]
        });
    }

    let value = match chain {
        Chain::Neg => builder.add_op(CoreSemanticOp::Neg, &[x]).unwrap()[0],
        Chain::Exp => builder.add_op(CoreSemanticOp::Exp, &[x]).unwrap()[0],
        Chain::Conj => builder.add_op(CoreSemanticOp::Conj, &[x]).unwrap()[0],
        Chain::Reverse => builder
            .add_op(CoreSemanticOp::Reverse { axes: vec![axis] }, &[x])
            .unwrap()[0],
        Chain::BroadcastMultiply => {
            let broadcasted = builder
                .add_op(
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
                        dims: vec![0, 1],
                    },
                    &[y.unwrap(), x],
                )
                .unwrap()[0];
            builder
                .add_op(CoreSemanticOp::Mul, &[x, broadcasted])
                .unwrap()[0]
        }
        Chain::ReduceRows => builder
            .add_op(CoreSemanticOp::ReduceSum { axes: vec![0] }, &[x])
            .unwrap()[0],
        Chain::ReduceColumns => builder
            .add_op(CoreSemanticOp::ReduceSum { axes: vec![1] }, &[x])
            .unwrap()[0],
        Chain::TransposeExp => {
            let transposed = builder
                .add_op(CoreSemanticOp::Transpose { perm: vec![1, 0] }, &[x])
                .unwrap()[0];
            builder.add_op(CoreSemanticOp::Exp, &[transposed]).unwrap()[0]
        }
        Chain::ExpandBroadcast => builder
            .add_op(
                CoreSemanticOp::BroadcastInDim {
                    shape: vec![
                        DimExpr::Const(2),
                        DimExpr::InputDim {
                            input_idx: 0,
                            axis: 0,
                        },
                        DimExpr::InputDim {
                            input_idx: 0,
                            axis: 1,
                        },
                    ],
                    dims: vec![1, 2],
                },
                &[x],
            )
            .unwrap()[0],
        Chain::BoundedSingletonBroadcast => builder
            .add_op(
                CoreSemanticOp::BroadcastInDim {
                    shape: vec![
                        DimExpr::InputDim {
                            input_idx: 0,
                            axis: 0,
                        },
                        DimExpr::Const(3),
                    ],
                    dims: vec![0, 1],
                },
                &[x],
            )
            .unwrap()[0],
        Chain::NegBoundedSingletonBroadcast => {
            let negated = builder.add_op(CoreSemanticOp::Neg, &[x]).unwrap()[0];
            builder
                .add_op(
                    CoreSemanticOp::BroadcastInDim {
                        shape: vec![
                            DimExpr::InputDim {
                                input_idx: 0,
                                axis: 0,
                            },
                            DimExpr::Const(3),
                        ],
                        dims: vec![0, 1],
                    },
                    &[negated],
                )
                .unwrap()[0]
        }
        Chain::NegBoundedSingletonMultiply => {
            let negated = builder.add_op(CoreSemanticOp::Neg, &[x]).unwrap()[0];
            let second = y.unwrap();
            let expanded = builder
                .add_op(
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
                        dims: vec![0, 1],
                    },
                    &[negated, second],
                )
                .unwrap()[0];
            builder
                .add_op(CoreSemanticOp::Mul, &[expanded, second])
                .unwrap()[0]
        }
        Chain::EqualBoundBroadcast => builder
            .add_op(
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
                        DimExpr::Const(3),
                    ],
                    dims: vec![0, 1, 2],
                },
                &[x],
            )
            .unwrap()[0],
        Chain::ReshapeFlatExp => {
            let flattened_extent = DimExpr::Mul(
                Box::new(DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                }),
                Box::new(DimExpr::InputDim {
                    input_idx: 0,
                    axis: 1,
                }),
            );
            let flattened = builder
                .add_op(
                    CoreSemanticOp::Reshape {
                        to_shape: vec![flattened_extent],
                    },
                    &[x],
                )
                .unwrap()[0];
            builder.add_op(CoreSemanticOp::Exp, &[flattened]).unwrap()[0]
        }
    };
    let value_rank = chain.rank(shape.len());
    let conjugated = if dtype == DType::C64 {
        builder.add_op(CoreSemanticOp::Conj, &[value]).unwrap()[0]
    } else {
        value
    };
    let squared = builder
        .add_op(CoreSemanticOp::Mul, &[value, conjugated])
        .unwrap()[0];
    let output = builder
        .add_op(
            CoreSemanticOp::ReduceSum {
                axes: (0..value_rank).collect(),
            },
            &[squared],
        )
        .unwrap()[0];
    builder.finish(&[output]).unwrap()
}

fn run(program: &FrozenProgram, inputs: &[&Tensor]) -> Vec<Tensor> {
    let compiled = GraphCompiler::new()
        .compile_frozen_program(program)
        .unwrap();
    run_on_cpu(&cpu_runtime(), &compiled, inputs).unwrap()
}

fn gradients(
    program: &FrozenProgram,
    inputs: &[Tensor],
    active: &[bool],
    seed: &Tensor,
) -> Vec<Tensor> {
    let ad = AdContext::builder().build().unwrap();
    let vjp = ad.vjp_program(program, active, &[true]).unwrap();
    let mut args: Vec<_> = inputs.iter().collect();
    args.push(seed);
    run(vjp.frozen(), &args)
}

fn input(dtype: DType, shape: &[usize], seed: usize) -> Tensor {
    let len = shape.iter().product();
    match dtype {
        DType::F64 => Tensor::from_vec_col_major(
            shape.to_vec(),
            (0..len)
                .map(|index| (index + seed + 1) as f64 / 7.0)
                .collect(),
        )
        .unwrap(),
        DType::C64 => Tensor::from_vec_col_major(
            shape.to_vec(),
            (0..len)
                .map(|index| {
                    Complex64::new(
                        (index + seed + 1) as f64 / 7.0,
                        (2 * index + seed + 1) as f64 / 11.0,
                    )
                })
                .collect(),
        )
        .unwrap(),
        _ => unreachable!("bounded VJP cases use only F64 and C64"),
    }
}

#[derive(Clone, Copy, Debug)]
enum SoftmaxIntermediate {
    None,
    Neg,
    Transpose,
    Reshape,
}

fn masked_softmax_mask_shape(axis: usize, intermediate: SoftmaxIntermediate) -> Vec<usize> {
    match intermediate {
        SoftmaxIntermediate::Reshape => vec![1],
        SoftmaxIntermediate::None | SoftmaxIntermediate::Neg | SoftmaxIntermediate::Transpose => {
            if axis == 0 {
                vec![1, 3]
            } else {
                vec![4, 1]
            }
        }
    }
}

fn bounded_masked_softmax_program(
    axis: usize,
    size: usize,
    dynamic: bool,
    log: bool,
    intermediate: SoftmaxIntermediate,
) -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let mut x = builder
        .input(ProgramInputSpec::new(
            DType::F64,
            [DimExpr::Const(4), DimExpr::Const(3)],
        ))
        .unwrap();
    let mask_shape = masked_softmax_mask_shape(axis, intermediate);
    let mask = builder
        .input(ProgramInputSpec::new(
            DType::Bool,
            mask_shape.into_iter().map(DimExpr::Const),
        ))
        .unwrap();
    let size_input = builder
        .input(ProgramInputSpec::new(DType::F64, Vec::<DimExpr>::new()))
        .unwrap();
    if dynamic {
        x = builder
            .add_op(CoreSemanticOp::DynamicTruncate { axis }, &[x, size_input])
            .unwrap()[0];
    } else {
        let mut limits = vec![4, 3];
        limits[axis] = size;
        x = builder
            .add_op(
                CoreSemanticOp::Slice(SliceConfig {
                    starts: vec![0, 0],
                    limits,
                    strides: vec![1, 1],
                }),
                &[x],
            )
            .unwrap()[0];
    }
    let softmax_axis = match intermediate {
        SoftmaxIntermediate::None => 1,
        SoftmaxIntermediate::Neg => {
            x = builder.add_op(CoreSemanticOp::Neg, &[x]).unwrap()[0];
            1
        }
        SoftmaxIntermediate::Transpose => {
            x = builder
                .add_op(CoreSemanticOp::Transpose { perm: vec![1, 0] }, &[x])
                .unwrap()[0];
            1
        }
        SoftmaxIntermediate::Reshape => {
            let flattened_extent = DimExpr::Mul(
                Box::new(DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                }),
                Box::new(DimExpr::InputDim {
                    input_idx: 0,
                    axis: 1,
                }),
            );
            x = builder
                .add_op(
                    CoreSemanticOp::Reshape {
                        to_shape: vec![flattened_extent],
                    },
                    &[x],
                )
                .unwrap()[0];
            0
        }
    };
    let mask = if matches!(intermediate, SoftmaxIntermediate::Transpose) {
        builder
            .add_op(CoreSemanticOp::Transpose { perm: vec![1, 0] }, &[mask])
            .unwrap()[0]
    } else {
        mask
    };
    let softmax = builder
        .add_op(
            CoreSemanticOp::Softmax {
                axis: softmax_axis,
                log,
                masked: true,
            },
            &[x, mask],
        )
        .unwrap()[0];
    let output = if log {
        softmax
    } else {
        let squared = builder
            .add_op(CoreSemanticOp::Mul, &[softmax, softmax])
            .unwrap()[0];
        let rank = if matches!(intermediate, SoftmaxIntermediate::Reshape) {
            1
        } else {
            2
        };
        builder
            .add_op(
                CoreSemanticOp::ReduceSum {
                    axes: (0..rank).collect(),
                },
                &[squared],
            )
            .unwrap()[0]
    };
    builder.finish(&[output]).unwrap()
}

fn check_bounded_masked_softmax(axis: usize, size: usize, intermediate: SoftmaxIntermediate) {
    let source = bounded_masked_softmax_program(axis, size, true, false, intermediate);
    let reference = bounded_masked_softmax_program(axis, size, false, false, intermediate);
    let mask_shape = masked_softmax_mask_shape(axis, intermediate);
    let inputs = vec![
        input(DType::F64, &[4, 3], 0),
        Tensor::from_vec_col_major(mask_shape.clone(), vec![true; mask_shape.iter().product()])
            .unwrap(),
        Tensor::from_vec_col_major(vec![], vec![size as f64]).unwrap(),
    ];
    let seed = Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap();
    let actual = gradients(&source, &inputs, &[true, false, false], &seed);
    let expected = gradients(&reference, &inputs, &[true, false, false], &seed);
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual[0].shape(), expected[0].shape());
    for (index, (&actual, &expected)) in actual[0]
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(expected[0].as_slice::<f64>().unwrap())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "masked softmax axis={axis} size={size} intermediate={intermediate:?} gradient[{index}]: {actual} != {expected}"
        );
    }
}

fn check_bounded_masked_log_softmax_jvp(
    axis: usize,
    size: usize,
    intermediate: SoftmaxIntermediate,
) {
    let source = bounded_masked_softmax_program(axis, size, true, true, intermediate);
    let reference = bounded_masked_softmax_program(axis, size, false, true, intermediate);
    let mask_shape = masked_softmax_mask_shape(axis, intermediate);
    let inputs = [
        input(DType::F64, &[4, 3], 0),
        Tensor::from_vec_col_major(mask_shape.clone(), vec![true; mask_shape.iter().product()])
            .unwrap(),
        Tensor::from_vec_col_major(vec![], vec![size as f64]).unwrap(),
        input(DType::F64, &[4, 3], 5),
    ];
    let ad = AdContext::builder().build().unwrap();
    let actual_jvp = ad.jvp_program(&source, &[true, false, false]).unwrap();
    let expected_jvp = ad.jvp_program(&reference, &[true, false, false]).unwrap();
    let input_refs = inputs.iter().collect::<Vec<_>>();
    let actual = run(actual_jvp.frozen(), &input_refs);
    let expected = run(expected_jvp.frozen(), &input_refs);

    assert_eq!(actual.len(), 1);
    assert_eq!(expected.len(), 1);
    assert_eq!(actual[0].shape(), expected[0].shape());
    let actual_values = actual[0].as_slice::<f64>().unwrap();
    let expected_values = expected[0].as_slice::<f64>().unwrap();
    for (index, (&actual, &expected)) in actual_values.iter().zip(expected_values).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "masked log-softmax axis={axis} size={size} intermediate={intermediate:?} JVP[{index}]: {actual} != {expected}; actual={:?}, expected={:?}",
            actual_values,
            expected_values,
        );
    }
}

fn check_case(dtype: DType, shape: &[usize], axis: usize, size: usize, chain: Chain) {
    let source = bounded_program(dtype, shape, axis, size, chain, true);
    let reference = bounded_program(dtype, shape, axis, size, chain, false);
    let mut inputs = vec![input(dtype, shape, 0)];
    let mut active = vec![true];
    if chain.has_second_input() {
        let second_shape = match chain {
            Chain::BroadcastMultiply => vec![1, 1],
            Chain::NegBoundedSingletonMultiply => vec![4, 3],
            _ => unreachable!("only binary chains have a second input"),
        };
        inputs.push(input(dtype, &second_shape, 3));
        active.push(true);
    }
    inputs.push(Tensor::from_vec_col_major(vec![], vec![size as f64]).unwrap());
    active.push(false);
    let seed = match dtype {
        DType::F64 => Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap(),
        DType::C64 => Tensor::from_vec_col_major(vec![], vec![Complex64::new(1.0, 0.0)]).unwrap(),
        _ => unreachable!("bounded VJP cases use only F64 and C64"),
    };

    let actual = gradients(&source, &inputs, &active, &seed);
    let expected = gradients(&reference, &inputs, &active, &seed);
    let context = format!("{chain:?} dtype={dtype:?} shape={shape:?} axis={axis} size={size}");
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(actual.shape(), expected.shape(), "{context}");
        match dtype {
            DType::F64 => {
                let actual = actual.as_slice::<f64>().unwrap();
                let expected = expected.as_slice::<f64>().unwrap();
                for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 1e-12,
                        "{context} gradient[{index}]: {actual} != {expected}"
                    );
                }
            }
            DType::C64 => {
                let actual = actual.as_slice::<Complex64>().unwrap();
                let expected = expected.as_slice::<Complex64>().unwrap();
                for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).norm() <= 1e-12,
                        "{context} gradient[{index}]: {actual} != {expected}"
                    );
                }
            }
            _ => unreachable!("bounded VJP cases use only F64 and C64"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CompositionIntermediate {
    None,
    Neg,
    Transpose,
    Reshape,
}

#[derive(Clone, Copy, Debug)]
enum CompositionTail {
    Broadcast,
    BinaryBroadcast,
    ReduceSum,
    Reshape,
    MaskedSoftmax,
}

fn input_shape_expr(axis: usize) -> DimExpr {
    DimExpr::InputDim { input_idx: 0, axis }
}

fn bounded_composition_program(
    shape: [usize; 2],
    axis: usize,
    size: usize,
    dynamic: bool,
    intermediate: CompositionIntermediate,
    tail: CompositionTail,
) -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let mut x = builder
        .input(ProgramInputSpec::new(
            DType::F64,
            shape.into_iter().map(DimExpr::Const),
        ))
        .unwrap();
    let mask_shape = if matches!(tail, CompositionTail::MaskedSoftmax) {
        Some(match intermediate {
            CompositionIntermediate::Reshape => vec![1],
            CompositionIntermediate::None
            | CompositionIntermediate::Neg
            | CompositionIntermediate::Transpose => {
                if axis == 0 {
                    vec![1, shape[1]]
                } else {
                    vec![shape[0], 1]
                }
            }
        })
    } else {
        None
    };
    let mask = mask_shape.as_ref().map(|mask_shape| {
        builder
            .input(ProgramInputSpec::new(
                DType::Bool,
                mask_shape.iter().copied().map(DimExpr::Const),
            ))
            .unwrap()
    });
    let size_input = builder
        .input(ProgramInputSpec::new(DType::F64, Vec::<DimExpr>::new()))
        .unwrap();
    if dynamic {
        x = builder
            .add_op(CoreSemanticOp::DynamicTruncate { axis }, &[x, size_input])
            .unwrap()[0];
    } else {
        let mut limits = shape.to_vec();
        limits[axis] = size;
        x = builder
            .add_op(
                CoreSemanticOp::Slice(SliceConfig {
                    starts: vec![0, 0],
                    limits,
                    strides: vec![1, 1],
                }),
                &[x],
            )
            .unwrap()[0];
    }
    let mut mask = mask;
    let x_rank = match intermediate {
        CompositionIntermediate::None => 2,
        CompositionIntermediate::Neg => {
            x = builder.add_op(CoreSemanticOp::Neg, &[x]).unwrap()[0];
            2
        }
        CompositionIntermediate::Transpose => {
            x = builder
                .add_op(CoreSemanticOp::Transpose { perm: vec![1, 0] }, &[x])
                .unwrap()[0];
            if let Some(value) = mask {
                mask = Some(
                    builder
                        .add_op(CoreSemanticOp::Transpose { perm: vec![1, 0] }, &[value])
                        .unwrap()[0],
                );
            }
            2
        }
        CompositionIntermediate::Reshape => {
            let extent = DimExpr::Mul(Box::new(input_shape_expr(0)), Box::new(input_shape_expr(1)));
            x = builder
                .add_op(
                    CoreSemanticOp::Reshape {
                        to_shape: vec![extent],
                    },
                    &[x],
                )
                .unwrap()[0];
            1
        }
    };
    let (tail_value, tail_rank) = match tail {
        CompositionTail::Broadcast => {
            let mut output_shape = vec![DimExpr::Const(2)];
            output_shape.extend((0..x_rank).map(input_shape_expr));
            let value = builder
                .add_op(
                    CoreSemanticOp::BroadcastInDim {
                        shape: output_shape,
                        dims: (0..x_rank).map(|axis| axis + 1).collect(),
                    },
                    &[x],
                )
                .unwrap()[0];
            (value, x_rank + 1)
        }
        CompositionTail::BinaryBroadcast => {
            let reduced = builder
                .add_op(
                    CoreSemanticOp::ReduceSum {
                        axes: (0..x_rank).collect(),
                    },
                    &[x],
                )
                .unwrap()[0];
            let output_shape = (0..x_rank)
                .map(|axis| DimExpr::InputDim { input_idx: 1, axis })
                .collect();
            let expanded = builder
                .add_op(
                    CoreSemanticOp::BroadcastInDim {
                        shape: output_shape,
                        dims: Vec::new(),
                    },
                    &[reduced, x],
                )
                .unwrap()[0];
            let value = builder.add_op(CoreSemanticOp::Mul, &[x, expanded]).unwrap()[0];
            (value, x_rank)
        }
        CompositionTail::ReduceSum => (
            builder
                .add_op(
                    CoreSemanticOp::ReduceSum {
                        axes: (0..x_rank).collect(),
                    },
                    &[x],
                )
                .unwrap()[0],
            0,
        ),
        CompositionTail::Reshape => {
            let to_shape = if x_rank == 2 {
                vec![DimExpr::Mul(
                    Box::new(input_shape_expr(0)),
                    Box::new(input_shape_expr(1)),
                )]
            } else {
                vec![input_shape_expr(0), DimExpr::Const(1)]
            };
            let value = builder
                .add_op(CoreSemanticOp::Reshape { to_shape }, &[x])
                .unwrap()[0];
            (value, if x_rank == 2 { 1 } else { 2 })
        }
        CompositionTail::MaskedSoftmax => {
            let value = builder
                .add_op(
                    CoreSemanticOp::Softmax {
                        axis: x_rank - 1,
                        log: false,
                        masked: true,
                    },
                    &[x, mask.expect("masked softmax has a mask")],
                )
                .unwrap()[0];
            let squared = builder
                .add_op(CoreSemanticOp::Mul, &[value, value])
                .unwrap()[0];
            (squared, x_rank)
        }
    };
    let output = if tail_rank == 0 {
        tail_value
    } else {
        builder
            .add_op(
                CoreSemanticOp::ReduceSum {
                    axes: (0..tail_rank).collect(),
                },
                &[tail_value],
            )
            .unwrap()[0]
    };
    builder.finish(&[output]).unwrap()
}

fn check_bounded_composition(
    shape: [usize; 2],
    axis: usize,
    size: usize,
    intermediate: CompositionIntermediate,
    tail: CompositionTail,
) {
    let source = bounded_composition_program(shape, axis, size, true, intermediate, tail);
    let reference = bounded_composition_program(shape, axis, size, false, intermediate, tail);
    let mut inputs = vec![input(DType::F64, &shape, 0)];
    if matches!(tail, CompositionTail::MaskedSoftmax) {
        let mask_shape = match intermediate {
            CompositionIntermediate::Reshape => vec![1],
            CompositionIntermediate::None
            | CompositionIntermediate::Neg
            | CompositionIntermediate::Transpose => {
                if axis == 0 {
                    vec![1, shape[1]]
                } else {
                    vec![shape[0], 1]
                }
            }
        };
        inputs.push(
            Tensor::from_vec_col_major(mask_shape.clone(), vec![true; mask_shape.iter().product()])
                .unwrap(),
        );
    }
    inputs.push(Tensor::from_vec_col_major(vec![], vec![size as f64]).unwrap());
    let seed = Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap();
    let active = if matches!(tail, CompositionTail::MaskedSoftmax) {
        vec![true, false, false]
    } else {
        vec![true, false]
    };
    let actual = gradients(&source, &inputs, &active, &seed);
    let expected = gradients(&reference, &inputs, &active, &seed);
    let context = format!(
        "shape={shape:?} axis={axis} size={size} intermediate={intermediate:?} tail={tail:?}"
    );
    assert_eq!(actual.len(), expected.len(), "{context}");
    assert_eq!(actual[0].shape(), expected[0].shape(), "{context}");
    for (index, (&actual, &expected)) in actual[0]
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(expected[0].as_slice::<f64>().unwrap())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "{context} gradient[{index}]: {actual} != {expected}"
        );
    }
}

#[test]
fn bounded_vjps_match_direct_short_slice_gradients() {
    for size in [0, 1, 2, 4] {
        check_case(DType::F64, &[4], 0, size, Chain::Exp);
        check_case(DType::F64, &[4, 3], 0, size, Chain::Neg);
        check_case(DType::F64, &[4, 3], 0, size, Chain::Reverse);
        check_case(DType::F64, &[4, 3], 0, size, Chain::ReduceRows);
        check_case(DType::F64, &[4, 3], 0, size, Chain::ReduceColumns);
        check_case(DType::F64, &[4, 3], 0, size, Chain::TransposeExp);
        check_case(DType::F64, &[4, 3], 0, size, Chain::ExpandBroadcast);
        check_case(DType::F64, &[4, 3], 0, size, Chain::ReshapeFlatExp);
        check_case(DType::F64, &[4, 3], 0, size, Chain::BroadcastMultiply);
    }
    for size in [0, 1, 2, 3] {
        check_case(DType::F64, &[4, 3], 1, size, Chain::Neg);
        check_case(DType::F64, &[4, 3], 1, size, Chain::Reverse);
        check_case(DType::F64, &[4, 3], 1, size, Chain::ReduceRows);
        check_case(DType::F64, &[4, 3], 1, size, Chain::ReduceColumns);
        check_case(DType::F64, &[4, 3], 1, size, Chain::TransposeExp);
        check_case(DType::F64, &[4, 3], 1, size, Chain::ExpandBroadcast);
        check_case(DType::F64, &[4, 3], 1, size, Chain::ReshapeFlatExp);
        check_case(DType::F64, &[4, 3], 1, size, Chain::BroadcastMultiply);
    }
    for size in [0, 1, 2, 3] {
        check_case(DType::C64, &[3, 2], 0, size, Chain::Conj);
    }
    for size in [0, 1, 2] {
        check_case(DType::C64, &[3, 2], 1, size, Chain::Conj);
    }
}

#[test]
fn bounded_vjp_keeps_runtime_extent_when_reducing_other_axis() {
    for size in [0, 1, 2, 4] {
        check_case(DType::F64, &[4, 3], 0, size, Chain::ReduceColumns);
    }
}

#[test]
fn bounded_singleton_broadcast_vjp_uses_runtime_extent() {
    for size in [0, 1, 2, 4] {
        check_case(
            DType::F64,
            &[4, 1],
            0,
            size,
            Chain::BoundedSingletonBroadcast,
        );
        check_case(
            DType::F64,
            &[4, 1],
            0,
            size,
            Chain::NegBoundedSingletonBroadcast,
        );
    }
}

#[test]
fn bounded_singleton_binary_vjp_uses_runtime_extent() {
    for size in [2, 4] {
        check_case(
            DType::F64,
            &[4, 1],
            0,
            size,
            Chain::NegBoundedSingletonMultiply,
        );
    }
    for size in [0, 1] {
        check_case(
            DType::F64,
            &[1, 3],
            0,
            size,
            Chain::NegBoundedSingletonMultiply,
        );
    }
}

#[test]
fn bounded_vjp_keeps_runtime_axis_when_bounds_are_equal() {
    for size in [0, 1, 2, 4] {
        check_case(DType::F64, &[4, 4, 1], 1, size, Chain::EqualBoundBroadcast);
    }
}

#[test]
fn bounded_reshape_vjp_uses_runtime_extent() {
    for size in [0, 1, 2, 4] {
        check_case(DType::F64, &[4, 3], 0, size, Chain::ReshapeFlatExp);
    }
    for size in [0, 1, 2, 3] {
        check_case(DType::F64, &[4, 3], 1, size, Chain::ReshapeFlatExp);
    }
    check_case(DType::F64, &[4, 0], 0, 2, Chain::ReshapeFlatExp);
}

#[test]
fn bounded_upper_bound_one_can_have_zero_runtime_extent() {
    check_case(DType::F64, &[1, 3], 0, 0, Chain::ReduceColumns);
}

#[test]
fn bounded_masked_softmax_vjp_matches_direct_short_slice() {
    for intermediate in [
        SoftmaxIntermediate::None,
        SoftmaxIntermediate::Neg,
        SoftmaxIntermediate::Transpose,
        SoftmaxIntermediate::Reshape,
    ] {
        for (axis, sizes) in [(0, [0, 1, 2, 4]), (1, [0, 1, 2, 3])] {
            for size in sizes {
                check_bounded_masked_softmax(axis, size, intermediate);
            }
        }
    }
}

#[test]
fn bounded_masked_log_softmax_jvp_uses_runtime_mask_shape() {
    for intermediate in [
        SoftmaxIntermediate::None,
        SoftmaxIntermediate::Neg,
        SoftmaxIntermediate::Transpose,
        SoftmaxIntermediate::Reshape,
    ] {
        for (axis, sizes) in [(0, [0, 1, 2, 4]), (1, [0, 1, 2, 3])] {
            for size in sizes {
                check_bounded_masked_log_softmax_jvp(axis, size, intermediate);
            }
        }
    }
}

#[test]
fn bounded_vjp_compositions_match_short_matrix_references() {
    let intermediates = [
        CompositionIntermediate::None,
        CompositionIntermediate::Neg,
        CompositionIntermediate::Transpose,
        CompositionIntermediate::Reshape,
    ];
    let tails = [
        CompositionTail::Broadcast,
        CompositionTail::BinaryBroadcast,
        CompositionTail::ReduceSum,
        CompositionTail::Reshape,
        CompositionTail::MaskedSoftmax,
    ];
    for shape in [[4, 4], [4, 1], [1, 4]] {
        for axis in 0..2 {
            let extent = shape[axis];
            let mut sizes = vec![0, 1, extent / 2, extent];
            sizes.sort_unstable();
            sizes.dedup();
            for size in sizes {
                for intermediate in intermediates {
                    for tail in tails {
                        check_bounded_composition(shape, axis, size, intermediate, tail);
                    }
                }
            }
        }
    }
}
