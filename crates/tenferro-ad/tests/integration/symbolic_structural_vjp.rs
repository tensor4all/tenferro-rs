//! Reverse mode of the structural operations when the input lengths are
//! symbolic, as they are in a recorded sub-program (#3464).
//!
//! Every operation here is linear in its differentiated inputs, so a gradient is
//! checked in two independent ways: bit for bit against the program declared with
//! concrete lengths, and through `<ct, op(x)> = sum <grad_i, x_i>`.

use tenferro_ad::semantic_transform::SemanticAdTransformError;
use tenferro_ad::AdContext;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, SemanticProgramBuilder,
};
use tenferro_runtime::GraphCompiler;
use tenferro_tensor::{DType, PadConfig, SliceConfig, Tensor};

use crate::support::{cpu_runtime, run_on_cpu};

/// Small distinct integers, so every sum below is exact.
fn data(shape: &[usize], seed: usize) -> Tensor {
    let len = shape.iter().product();
    let values = (0..len)
        .map(|i| ((i * 7 + seed * 5) % 23) as f64 - 11.0)
        .collect();
    Tensor::from_vec_col_major(shape.to_vec(), values).unwrap()
}

fn dot(x: &Tensor, y: &Tensor) -> f64 {
    assert_eq!(x.shape(), y.shape());
    let (x, y) = (x.as_slice::<f64>().unwrap(), y.as_slice::<f64>().unwrap());
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn program(op: &CoreSemanticOp, specs: Vec<(DType, Vec<DimExpr>)>) -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let inputs: Vec<_> = specs
        .into_iter()
        .map(|(dtype, shape)| builder.input(ProgramInputSpec::new(dtype, shape)).unwrap())
        .collect();
    let output = builder.add_op(op.clone(), &inputs).unwrap()[0];
    builder.finish(&[output]).unwrap()
}

fn concrete(op: &CoreSemanticOp, inputs: &[Tensor]) -> FrozenProgram {
    let specs = inputs.iter().map(|input| {
        let shape = input.shape().iter().map(|&n| DimExpr::Const(n)).collect();
        (input.dtype(), shape)
    });
    program(op, specs.collect())
}

fn symbolic(op: &CoreSemanticOp, inputs: &[Tensor]) -> FrozenProgram {
    let specs = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| (input.dtype(), DimExpr::input_shape(i, input.shape().len())));
    program(op, specs.collect())
}

fn run(program: &FrozenProgram, inputs: &[&Tensor]) -> Vec<Tensor> {
    let compiled = GraphCompiler::new()
        .compile_frozen_program(program)
        .unwrap();
    run_on_cpu(&cpu_runtime(), &compiled, inputs).unwrap()
}

fn gradients(
    source: &FrozenProgram,
    inputs: &[Tensor],
    active: &[bool],
    cotangent: &Tensor,
) -> Vec<Tensor> {
    let ad = AdContext::builder().build().unwrap();
    let vjp = ad.vjp_program(source, active, &[true]).unwrap();
    let mut arguments: Vec<_> = inputs.iter().collect();
    arguments.push(cotangent);
    run(vjp.frozen(), &arguments)
}

/// Check the gradients of `source` for the `active` inputs and return them.
fn check_program(
    source: &FrozenProgram,
    op: &CoreSemanticOp,
    inputs: &[Tensor],
    active: &[bool],
) -> Vec<Tensor> {
    // The output as a function of the active inputs alone.
    let zeros: Vec<_> = inputs
        .iter()
        .map(|input| {
            let zeros = vec![0.0; input.shape().iter().product()];
            Tensor::from_vec_col_major(input.shape().to_vec(), zeros).unwrap()
        })
        .collect();
    let arguments: Vec<_> = (0..inputs.len())
        .map(|i| {
            if active[i] || inputs[i].dtype() != DType::F64 {
                &inputs[i]
            } else {
                &zeros[i]
            }
        })
        .collect();
    let output = run(&concrete(op, inputs), &arguments);
    let cotangent = data(output[0].shape(), 3);

    let actual = gradients(source, inputs, active, &cotangent);
    let expected = gradients(&concrete(op, inputs), inputs, active, &cotangent);
    let differentiated: Vec<_> = inputs
        .iter()
        .zip(active)
        .filter_map(|(input, &active)| active.then_some(input))
        .collect();
    assert_eq!(actual.len(), differentiated.len());
    let mut paired = 0.0;
    for ((actual, expected), input) in actual.iter().zip(&expected).zip(&differentiated) {
        assert_eq!(actual.shape(), input.shape(), "{op:?} {active:?}");
        assert_eq!(
            actual.as_slice::<f64>().unwrap(),
            expected.as_slice::<f64>().unwrap(),
            "{op:?} {active:?}"
        );
        paired += dot(actual, input);
    }
    assert_eq!(dot(&cotangent, &output[0]), paired, "{op:?} {active:?}");
    actual
}

fn check(op: &CoreSemanticOp, inputs: &[Tensor], active: &[bool]) {
    check_program(&symbolic(op, inputs), op, inputs, active);
}

fn concatenate(axis: usize, input_count: usize) -> CoreSemanticOp {
    CoreSemanticOp::Concatenate { axis, input_count }
}

#[test]
fn concatenate_vjp_splits_symbolic_lengths_on_every_axis() {
    // Lengths along the concatenated axis, with empty inputs in every position.
    for lengths in [
        vec![2, 3],
        vec![1, 4, 2],
        vec![0, 3, 2],
        vec![2, 0, 3],
        vec![2, 3, 0],
        vec![0, 0],
        vec![4],
    ] {
        let count = lengths.len();
        for axis in 0..3 {
            let inputs: Vec<_> = lengths
                .iter()
                .enumerate()
                .map(|(i, &length)| {
                    let mut shape = [2, 3, 2];
                    shape[axis] = length;
                    data(&shape, i)
                })
                .collect();
            // Every non-empty choice of differentiated inputs.
            for mask in 1..1_usize << count {
                let active: Vec<_> = (0..count).map(|i| mask >> i & 1 == 1).collect();
                check(&concatenate(axis, count), &inputs, &active);
            }
        }
    }
}

#[test]
fn concatenate_vjp_handles_an_empty_axis_that_is_not_concatenated() {
    let inputs = [data(&[2, 0], 0), data(&[3, 0], 1)];
    check(&concatenate(0, 2), &inputs, &[true, true]);
}

#[test]
fn concatenate_vjp_accepts_partly_symbolic_lengths() {
    let op = concatenate(1, 3);
    let inputs = [data(&[2, 1], 0), data(&[2, 3], 1), data(&[2, 2], 2)];
    let symbol = |input_idx, axis| DimExpr::InputDim { input_idx, axis };
    for shapes in [
        // Only the other axis is symbolic, so every offset is known.
        [
            vec![symbol(0, 0), 1.into()],
            vec![symbol(0, 0), 3.into()],
            vec![symbol(0, 0), 2.into()],
        ],
        // One symbolic length hides the offsets after it.
        [
            vec![2.into(), 1.into()],
            vec![2.into(), symbol(1, 1)],
            vec![2.into(), 2.into()],
        ],
    ] {
        let specs = shapes.into_iter().map(|shape| (DType::F64, shape));
        let source = program(&op, specs.collect());
        check_program(&source, &op, &inputs, &[true, true, true]);
    }
}

#[test]
fn one_symbolic_concatenate_vjp_program_serves_several_lengths() {
    let op = concatenate(0, 2);
    let ad = AdContext::builder().build().unwrap();
    let source = symbolic(&op, &[data(&[1], 0), data(&[1], 1)]);
    let vjp = ad.vjp_program(&source, &[true, true], &[true]).unwrap();
    let compiled = GraphCompiler::new()
        .compile_frozen_program(vjp.frozen())
        .unwrap();
    for (m, n) in [(2, 3), (4, 1), (0, 2)] {
        let (x, y, cotangent) = (data(&[m], 0), data(&[n], 1), data(&[m + n], 2));
        let actual = run_on_cpu(&cpu_runtime(), &compiled, &[&x, &y, &cotangent]).unwrap();
        let expected = cotangent.as_slice::<f64>().unwrap();
        assert_eq!(actual[0].as_slice::<f64>().unwrap(), &expected[..m]);
        assert_eq!(actual[1].as_slice::<f64>().unwrap(), &expected[m..]);
    }
}

#[test]
fn concatenate_vjp_follows_a_length_known_only_as_a_bound() {
    // `sum(z * z)` for `z = concatenate(truncate(x, size), y)`, whose first
    // length is set by data. The output is a scalar because a program input,
    // here the cotangent, cannot have a bounded length.
    let mut builder = SemanticProgramBuilder::new();
    let mut input = |shape: Vec<DimExpr>| {
        builder
            .input(ProgramInputSpec::new(DType::F64, shape))
            .unwrap()
    };
    let (x, y, size) = (input(vec![4.into()]), input(vec![3.into()]), input(vec![]));
    let head = builder
        .add_op(CoreSemanticOp::DynamicTruncate { axis: 0 }, &[x, size])
        .unwrap()[0];
    let joined = builder.add_op(concatenate(0, 2), &[head, y]).unwrap()[0];
    let squares = builder
        .add_op(CoreSemanticOp::Mul, &[joined, joined])
        .unwrap()[0];
    let output = builder
        .add_op(CoreSemanticOp::ReduceSum { axes: vec![0] }, &[squares])
        .unwrap()[0];
    let source = builder.finish(&[output]).unwrap();

    let vector = |values: Vec<f64>| Tensor::from_vec_col_major(vec![values.len()], values).unwrap();
    let scalar = |value: f64| Tensor::from_vec_col_major(vec![], vec![value]).unwrap();
    let inputs = [
        vector(vec![1.0, 2.0, 3.0, 4.0]),
        vector(vec![5.0, 6.0, 7.0]),
        scalar(2.0),
    ];
    let actual = gradients(&source, &inputs, &[true, true, false], &scalar(1.0));
    assert_eq!(actual[0].as_slice::<f64>().unwrap(), &[2.0, 4.0, 0.0, 0.0]);
    assert_eq!(actual[1].as_slice::<f64>().unwrap(), &[10.0, 12.0, 14.0]);
}

#[test]
fn symbolic_concatenate_vjp_can_be_differentiated_again() {
    // The VJP is linear in its cotangent: its JVP is the VJP of the tangent, and
    // its own VJP concatenates.
    let op = concatenate(0, 2);
    let inputs = [data(&[2, 2], 0), data(&[3, 2], 1)];
    let [x, y] = &inputs;
    let (cotangent, tangent) = (data(&[5, 2], 2), data(&[5, 2], 4));
    let source = symbolic(&op, &inputs);
    let ad = AdContext::builder().build().unwrap();
    let vjp = ad.vjp_program(&source, &[true, true], &[true]).unwrap();

    let forward = ad.jvp_program(vjp.frozen(), &[false, false, true]).unwrap();
    let actual = run(forward.frozen(), &[x, y, &cotangent, &tangent]);
    let expected = gradients(&source, &inputs, &[true, true], &tangent);
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(
            actual.as_slice::<f64>().unwrap(),
            expected.as_slice::<f64>().unwrap()
        );
    }

    let reverse = ad
        .vjp_program(vjp.frozen(), &[false, false, true], &[true, true])
        .unwrap();
    let actual = run(reverse.frozen(), &[x, y, &cotangent, x, y]);
    let expected = run(&source, &[x, y]);
    assert_eq!(
        actual[0].as_slice::<f64>().unwrap(),
        expected[0].as_slice::<f64>().unwrap()
    );
}

#[test]
fn slice_vjp_pads_to_symbolic_lengths() {
    for (starts, limits, strides) in [
        (vec![0, 0], vec![5, 4], vec![1, 1]),
        (vec![1, 2], vec![4, 3], vec![1, 1]),
        (vec![1, 0], vec![5, 4], vec![3, 2]),
        (vec![2, 1], vec![2, 4], vec![1, 1]),
        (vec![5, 0], vec![5, 4], vec![2, 1]),
    ] {
        let op = CoreSemanticOp::Slice(SliceConfig {
            starts,
            limits,
            strides,
        });
        check(&op, &[data(&[5, 4], 0)], &[true]);
    }
}

fn pad(low: [i64; 2], high: [i64; 2], interior: [i64; 2]) -> CoreSemanticOp {
    CoreSemanticOp::Pad(PadConfig {
        edge_padding_low: low.to_vec(),
        edge_padding_high: high.to_vec(),
        interior_padding: interior.to_vec(),
    })
}

#[test]
fn pad_vjp_crops_symbolic_lengths() {
    for (low, high, shape) in [
        ([1, 0], [2, 3], [3, 2]),
        ([-1, 2], [1, -1], [3, 2]),
        ([-3, 0], [4, 0], [2, 2]),
        ([4, 0], [-3, 0], [2, 2]),
        ([1, 1], [2, 0], [0, 2]),
    ] {
        check(&pad(low, high, [0, 0]), &[data(&shape, 0)], &[true]);
    }
}

#[test]
fn pad_vjp_with_interior_padding_still_needs_concrete_lengths() {
    let source = symbolic(&pad([0, 0], [0, 0], [1, 0]), &[data(&[3, 2], 0)]);
    let ad = AdContext::builder().build().unwrap();
    let error = ad.vjp_program(&source, &[true], &[true]).unwrap_err();
    assert!(
        matches!(&error, SemanticAdTransformError::UnsupportedMetadata { message, .. }
            if message.contains("interior padding")),
        "{error:?}"
    );
}

#[test]
fn dynamic_update_slice_vjp_reads_symbolic_update_lengths() {
    // The last start is out of range and is clamped, as in the primal.
    for (update, starts) in [
        ([2, 1], [1_i64, 2]),
        ([5, 4], [0, 0]),
        ([0, 2], [3, 1]),
        ([2, 2], [4, 9]),
    ] {
        let starts = Tensor::from_vec_col_major(vec![2], starts.to_vec()).unwrap();
        let inputs = [data(&[5, 4], 0), data(&update, 1), starts];
        for active in [
            [true, true, false],
            [true, false, false],
            [false, true, false],
        ] {
            check(&CoreSemanticOp::DynamicUpdateSlice, &inputs, &active);
        }
    }
}
