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

/// Check the gradients of `loss = sum(z * z)`, `z = op(truncate(x, size), rest..)`,
/// whose first operand has a length known only as a bound along `axis`.
///
/// `d loss = 2 <z, dz>` and `z` is linear, so the gradients are those of `op`
/// at the truncated input with cotangent `2 z`, padded back with zeros.
fn check_truncated(
    op: &CoreSemanticOp,
    specs: Vec<Vec<DimExpr>>,
    inputs: &[Tensor],
    axis: usize,
    size: usize,
) {
    let mut builder = SemanticProgramBuilder::new();
    let mut operands: Vec<_> = specs
        .into_iter()
        .map(|shape| {
            builder
                .input(ProgramInputSpec::new(DType::F64, shape))
                .unwrap()
        })
        .collect();
    let size_input = builder
        .input(ProgramInputSpec::new(DType::F64, Vec::<DimExpr>::new()))
        .unwrap();
    operands[0] = builder
        .add_op(
            CoreSemanticOp::DynamicTruncate { axis },
            &[operands[0], size_input],
        )
        .unwrap()[0];
    let z = builder.add_op(op.clone(), &operands).unwrap()[0];
    let squares = builder.add_op(CoreSemanticOp::Mul, &[z, z]).unwrap()[0];
    let output = builder
        .add_op(CoreSemanticOp::ReduceSum { axes: vec![0, 1] }, &[squares])
        .unwrap()[0];
    let source = builder.finish(&[output]).unwrap();

    // The truncated operand and the expected gradient, from concrete programs.
    let mut limits = inputs[0].shape().to_vec();
    limits[axis] = size;
    let truncate = CoreSemanticOp::Slice(SliceConfig {
        starts: vec![0; 2],
        limits,
        strides: vec![1; 2],
    });
    let head = run(&concrete(&truncate, &inputs[..1]), &[&inputs[0]]).remove(0);
    let mut operand_values = vec![head];
    for input in &inputs[1..] {
        let values = input.as_slice::<f64>().unwrap().to_vec();
        operand_values.push(Tensor::from_vec_col_major(input.shape().to_vec(), values).unwrap());
    }
    let program = concrete(op, &operand_values);
    let z = run(&program, &operand_values.iter().collect::<Vec<_>>()).remove(0);
    let doubled = z.as_slice::<f64>().unwrap().iter().map(|z| 2.0 * z);
    let cotangent = Tensor::from_vec_col_major(z.shape().to_vec(), doubled.collect()).unwrap();
    let mut expected = gradients(
        &program,
        &operand_values,
        &vec![true; inputs.len()],
        &cotangent,
    );
    expected[0] = gradients(
        &concrete(&truncate, &inputs[..1]),
        &inputs[..1],
        &[true],
        &expected[0],
    )
    .remove(0);

    let scalar = |value: f64| Tensor::from_vec_col_major(vec![], vec![value]).unwrap();
    let (size_value, seed) = (scalar(size as f64), scalar(1.0));
    let mut active = vec![true; inputs.len()];
    active.push(false);
    let ad = AdContext::builder().build().unwrap();
    let vjp = ad.vjp_program(&source, &active, &[true]).unwrap();
    let mut arguments: Vec<_> = inputs.iter().collect();
    arguments.extend([&size_value, &seed]);
    let actual = run(vjp.frozen(), &arguments);
    for (actual, expected) in actual.iter().zip(&expected) {
        let context = format!("{op:?} axis {axis} size {size}");
        assert_eq!(actual.shape(), expected.shape(), "{context}");
        assert_eq!(
            actual.as_slice::<f64>().unwrap(),
            expected.as_slice::<f64>().unwrap(),
            "{context}"
        );
    }
}

/// The `[4, 3]` first input declared fully symbolic, symbolic on one axis, and
/// concrete.
fn first_input_specs() -> [Vec<DimExpr>; 4] {
    let symbol = |axis| DimExpr::InputDim { input_idx: 0, axis };
    [
        vec![symbol(0), symbol(1)],
        vec![4.into(), symbol(1)],
        vec![symbol(0), 3.into()],
        vec![4.into(), 3.into()],
    ]
}

#[test]
fn slice_vjp_follows_bounded_lengths() {
    // Every slice stays inside the truncated input.
    for (limit, sizes) in [(1, vec![1, 2, 4]), (0, vec![0, 2, 4])] {
        let op = CoreSemanticOp::Slice(SliceConfig {
            starts: vec![0, 1],
            limits: vec![limit, 3],
            strides: vec![1, 2],
        });
        for spec in first_input_specs() {
            for &size in &sizes {
                check_truncated(&op, vec![spec.clone()], &[data(&[4, 3], 0)], 0, size);
            }
        }
    }
}

#[test]
fn pad_vjp_follows_bounded_lengths() {
    for op in [pad([1, 0], [2, 1], [0, 0]), pad([2, -1], [0, 1], [0, 0])] {
        for spec in first_input_specs() {
            for size in [0, 2, 4] {
                check_truncated(&op, vec![spec.clone()], &[data(&[4, 3], 0)], 0, size);
            }
        }
    }
}

#[test]
fn concatenate_vjp_follows_bounded_lengths_of_a_matrix() {
    let second = |rows: usize| data(&[rows, 3], 1);
    for spec in first_input_specs() {
        for size in [0, 2, 4] {
            let other = DimExpr::input_shape(1, 2);
            let inputs = [data(&[4, 3], 0), second(2)];
            check_truncated(
                &concatenate(0, 2),
                vec![spec.clone(), other],
                &inputs,
                0,
                size,
            );
        }
    }
}

#[test]
fn concatenate_vjp_gives_each_input_its_own_dtype() {
    let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0]).unwrap();
    let inputs = [x, data(&[3], 1)];
    let source = symbolic(&concatenate(0, 2), &inputs);
    let cotangent = Tensor::from_vec_col_major(vec![5], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0]).unwrap();
    let actual = gradients(&source, &inputs, &[true, true], &cotangent);
    assert_eq!(actual[0].as_slice::<f32>().unwrap(), &[1.0, 2.0]);
    assert_eq!(actual[1].as_slice::<f64>().unwrap(), &[3.0, 4.0, 5.0]);
}

/// `sum(z * z)` for `z = update_slice(a, b, [1, 1])`, where `a` or `b` is
/// truncated to two rows.
fn check_truncated_update(truncate_operand: bool) {
    let mut builder = SemanticProgramBuilder::new();
    let mut input =
        |dtype, shape: Vec<DimExpr>| builder.input(ProgramInputSpec::new(dtype, shape)).unwrap();
    let mut a = input(DType::F64, DimExpr::input_shape(0, 2));
    let mut b = input(DType::F64, DimExpr::input_shape(1, 2));
    let starts = input(DType::I64, vec![2.into()]);
    let size = input(DType::F64, vec![]);
    let truncated = if truncate_operand { &mut a } else { &mut b };
    *truncated = builder
        .add_op(
            CoreSemanticOp::DynamicTruncate { axis: 0 },
            &[*truncated, size],
        )
        .unwrap()[0];
    let z = builder
        .add_op(CoreSemanticOp::DynamicUpdateSlice, &[a, b, starts])
        .unwrap()[0];
    let squares = builder.add_op(CoreSemanticOp::Mul, &[z, z]).unwrap()[0];
    let output = builder
        .add_op(CoreSemanticOp::ReduceSum { axes: vec![0, 1] }, &[squares])
        .unwrap()[0];
    let source = builder.finish(&[output]).unwrap();

    // `a` is 4 x 2 or cut to 2 x 2; `b` is 1 x 1, or 3 x 1 cut to 2 x 1.
    let vector = |shape: &[usize], values: Vec<f64>| {
        Tensor::from_vec_col_major(shape.to_vec(), values).unwrap()
    };
    let a = vector(&[4, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let (b, expected_a, expected_b) = if truncate_operand {
        (
            vector(&[1, 1], vec![9.0]),
            vec![2.0, 4.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
            vec![18.0],
        )
    } else {
        (
            vector(&[3, 1], vec![9.0, 10.0, 11.0]),
            vec![2.0, 4.0, 6.0, 8.0, 10.0, 0.0, 0.0, 16.0],
            vec![18.0, 20.0, 0.0],
        )
    };
    let inputs = [
        a,
        b,
        Tensor::from_vec_col_major(vec![2], vec![1_i64, 1]).unwrap(),
        vector(&[], vec![2.0]),
    ];
    let seed = vector(&[], vec![1.0]);
    let actual = gradients(&source, &inputs, &[true, true, false, false], &seed);
    assert_eq!(actual[0].as_slice::<f64>().unwrap(), expected_a);
    assert_eq!(actual[1].as_slice::<f64>().unwrap(), expected_b);
}

#[test]
fn dynamic_update_slice_vjp_follows_a_bounded_operand() {
    check_truncated_update(true);
}

#[test]
fn dynamic_update_slice_vjp_follows_a_bounded_update() {
    check_truncated_update(false);
}
