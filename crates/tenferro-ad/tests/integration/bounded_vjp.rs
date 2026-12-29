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
    TransposeExp,
    ExpandBroadcast,
}

impl Chain {
    fn has_second_input(self) -> bool {
        matches!(self, Self::BroadcastMultiply)
    }

    fn rank(self, input_rank: usize) -> usize {
        match self {
            Self::ReduceRows => input_rank - 1,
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
    let y = if chain.has_second_input() {
        Some(
            builder
                .input(ProgramInputSpec::new(
                    dtype,
                    [DimExpr::Const(1), DimExpr::Const(shape[1])],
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

fn check_case(dtype: DType, shape: &[usize], axis: usize, size: usize, chain: Chain) {
    let source = bounded_program(dtype, shape, axis, size, chain, true);
    let reference = bounded_program(dtype, shape, axis, size, chain, false);
    let mut inputs = vec![input(dtype, shape, 0)];
    let mut active = vec![true];
    if chain.has_second_input() {
        inputs.push(input(dtype, &[1, shape[1]], 3));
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

#[test]
fn bounded_vjps_match_direct_short_slice_gradients() {
    for size in [0, 2, 4] {
        check_case(DType::F64, &[4], 0, size, Chain::Exp);
        check_case(DType::F64, &[4, 3], 0, size, Chain::Neg);
        check_case(DType::F64, &[4, 3], 0, size, Chain::Reverse);
        check_case(DType::F64, &[2, 4], 1, size, Chain::Exp);
        check_case(DType::F64, &[4, 3], 0, size, Chain::ReduceRows);
        check_case(DType::F64, &[4, 3], 0, size, Chain::TransposeExp);
        check_case(DType::F64, &[4, 3], 0, size, Chain::ExpandBroadcast);
    }
    for size in [2, 4] {
        check_case(DType::F64, &[4, 3], 0, size, Chain::BroadcastMultiply);
    }
    for size in [0, 2, 3] {
        check_case(DType::C64, &[3, 2], 0, size, Chain::Conj);
    }
}
