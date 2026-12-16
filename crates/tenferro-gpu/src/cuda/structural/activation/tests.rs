use t4a_cuda_kernels::fusion::{emit_fusion, FusionOperand};

use super::activation_plan;

#[test]
fn softplus_plan_is_one_input_one_output_region_the_emitter_accepts() {
    for dtype in [t4a_cuda_kernels::DType::F32, t4a_cuda_kernels::DType::F64] {
        let plan = activation_plan(tenferro_tensor::ActivationOp::Softplus, dtype);
        assert_eq!(plan.inputs, 1);
        assert_eq!(plan.outputs, vec![FusionOperand::Value(5)]);
        let emitted = emit_fusion(&plan).expect("the catalogue emitter accepts softplus");
        let manifest = emitted.manifest();
        assert_eq!((manifest.inputs, manifest.outputs), (1, 1));
        assert!(emitted.source().contains("t4a_cuda_log1p("));
        assert!(emitted.source().contains("t4a_cuda_max("));
    }
}

use t4a_cuda_kernels::fusion::{FusionOp, FusionPlan};
use tenferro_tensor::ActivationOp;

/// One interpreted value: a scalar or a compare mask.
#[derive(Clone, Copy)]
enum Cell {
    Scalar(f64),
    Mask(bool),
}

/// Evaluate a one-input, one-output plan on `x` in f64, one instruction at a time, the
/// way the emitted kernel does (the scalar helpers are `exp`, `tanh`, `erf` of the f64
/// family).
fn interpret(plan: &FusionPlan, x: f64) -> f64 {
    let mut values: Vec<Cell> = Vec::new();
    let read = |values: &[Cell], operand: &FusionOperand| match *operand {
        FusionOperand::Input(0) => Cell::Scalar(x),
        FusionOperand::Input(_) => panic!("one-input plan"),
        FusionOperand::Value(i) => values[i as usize],
        FusionOperand::Const(bits) => Cell::Scalar(f64::from_bits(bits)),
    };
    for instruction in &plan.instructions {
        let operands: Vec<Cell> = instruction
            .operands
            .iter()
            .map(|operand| read(&values, operand))
            .collect();
        let scalar = |cell: Cell| match cell {
            Cell::Scalar(v) => v,
            Cell::Mask(_) => panic!("a mask where a scalar is required"),
        };
        let result = match instruction.op {
            FusionOp::Neg => Cell::Scalar(-scalar(operands[0])),
            FusionOp::Abs => Cell::Scalar(scalar(operands[0]).abs()),
            FusionOp::Exp => Cell::Scalar(scalar(operands[0]).exp()),
            FusionOp::Log1p => Cell::Scalar(scalar(operands[0]).ln_1p()),
            FusionOp::Tanh => Cell::Scalar(scalar(operands[0]).tanh()),
            FusionOp::Erf => Cell::Scalar(libm::erf(scalar(operands[0]))),
            FusionOp::Add => Cell::Scalar(scalar(operands[0]) + scalar(operands[1])),
            FusionOp::Mul => Cell::Scalar(scalar(operands[0]) * scalar(operands[1])),
            FusionOp::Div => Cell::Scalar(scalar(operands[0]) / scalar(operands[1])),
            FusionOp::Max => Cell::Scalar(scalar(operands[0]).max(scalar(operands[1]))),
            FusionOp::Gt => Cell::Mask(scalar(operands[0]) > scalar(operands[1])),
            FusionOp::Select => match operands[0] {
                Cell::Mask(true) => operands[1],
                Cell::Mask(false) => operands[2],
                Cell::Scalar(_) => panic!("select needs a mask"),
            },
            other => panic!("the interpreter does not model {other:?}"),
        };
        values.push(result);
    }
    match plan.outputs[0] {
        FusionOperand::Value(i) => match values[i as usize] {
            Cell::Scalar(v) => v,
            Cell::Mask(_) => panic!("a mask live-out"),
        },
        _ => panic!("the live-out is a value"),
    }
}

/// [`interpret`] with every value and constant rounded to `f32` after each instruction, as an
/// `F32` plan is evaluated.
fn interpret_f32(plan: &FusionPlan, x: f32) -> f32 {
    let rounded = FusionPlan {
        dtype: plan.dtype,
        inputs: plan.inputs,
        instructions: plan
            .instructions
            .iter()
            .map(|instruction| t4a_cuda_kernels::fusion::FusionInstruction {
                op: instruction.op,
                operands: instruction
                    .operands
                    .iter()
                    .map(|operand| match *operand {
                        FusionOperand::Const(bits) => {
                            FusionOperand::constant(f64::from(f64::from_bits(bits) as f32))
                        }
                        other => other,
                    })
                    .collect(),
            })
            .collect(),
        outputs: plan.outputs.clone(),
    };
    interpret(&rounded, f64::from(x)) as f32
}

/// The scalar definitions in `tenferro_runtime::composite`'s operation order, which the
/// plans mirror, so the assertion below is exact equality.
fn reference(op: ActivationOp, x: f64) -> f64 {
    let sigmoid = {
        let neg_abs = if x > -x { -x } else { x };
        let e = neg_abs.exp();
        (if x > -x { 1.0 } else { e }) / (1.0 + e)
    };
    match op {
        ActivationOp::Sigmoid => sigmoid,
        ActivationOp::Silu => x * sigmoid,
        ActivationOp::Softplus => {
            let neg_abs = if x > -x { -x } else { x };
            let tail = neg_abs.exp().ln_1p();
            if x > -x {
                x + tail
            } else {
                tail
            }
        }
        ActivationOp::Gelu => {
            let gate = 1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2);
            (x * gate) * 0.5
        }
        ActivationOp::GeluTanh => {
            let sqrt_2_over_pi = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
            let cube = (x * x) * x;
            let inner = (x + cube * 0.044_715) * sqrt_2_over_pi;
            (x * (1.0 + inner.tanh())) * 0.5
        }
    }
}

const OPS: [ActivationOp; 5] = [
    ActivationOp::Sigmoid,
    ActivationOp::Silu,
    ActivationOp::Softplus,
    ActivationOp::Gelu,
    ActivationOp::GeluTanh,
];

/// Fixed inputs: zeros, signs, a tiny and a large magnitude, and the infinities.
const INPUTS: [f64; 13] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -2.5,
    7.25,
    -7.25,
    1.0e-9,
    -40.0,
    40.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

#[test]
fn every_plan_equals_the_cpu_reference_exactly_on_fixed_inputs() {
    for op in OPS {
        let plan = activation_plan(op, t4a_cuda_kernels::DType::F64);
        for x in INPUTS {
            let got = interpret(&plan, x);
            let want = reference(op, x);
            // Softplus uses `max` where the composite selects; the two are equal on
            // non-NaN inputs (see `softplus_plan`), the sign of zero included.
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{op:?} at {x}: plan {got}, reference {want}"
            );
        }
    }
}

/// The `F32` plan carries its constants as `f64` bits that the emitter rounds to `f32`, so an
/// `F32` evaluation rounds every constant (and, here, every instruction result) to `f32`. The
/// interpreter below is the f64 one with that rounding applied to the constants, which is what
/// the emitted kernel sees: each F32 plan holds the same constants as its F64 twin, and the
/// rounded constant is the nearest `f32`.
#[test]
fn f32_plans_hold_the_same_constants_and_round_them_to_the_nearest_f32() {
    for op in OPS {
        let wide = activation_plan(op, t4a_cuda_kernels::DType::F64);
        let narrow = activation_plan(op, t4a_cuda_kernels::DType::F32);
        assert_eq!(wide.instructions.len(), narrow.instructions.len(), "{op:?}");
        for (w, n) in wide.instructions.iter().zip(&narrow.instructions) {
            assert_eq!(w.op, n.op, "{op:?}");
            for (a, b) in w.operands.iter().zip(&n.operands) {
                assert_eq!(a, b, "{op:?}: same operand in both dtypes");
                if let FusionOperand::Const(bits) = *a {
                    let value = f64::from_bits(bits);
                    let rounded = f64::from(value as f32);
                    assert!(
                        (rounded - value).abs() <= value.abs() * f64::from(f32::EPSILON),
                        "{op:?}: constant {value} rounds to {rounded}"
                    );
                }
            }
        }
        // The F32 plan evaluated with `f32` constants stays within f32 rounding of the f64
        // reference on the finite fixed inputs.
        for x in INPUTS
            .into_iter()
            .filter(|x| x.is_finite() && x.abs() < 30.0)
        {
            let got = f64::from(interpret_f32(&narrow, x as f32));
            let want = reference(op, f64::from(x as f32));
            assert!(
                (got - want).abs() <= 1.0e-5 * want.abs().max(1.0),
                "{op:?} at {x}: f32 plan {got}, reference {want}"
            );
        }
    }
}

#[test]
fn known_values_pin_the_definitions() {
    let value = |op, x| interpret(&activation_plan(op, t4a_cuda_kernels::DType::F64), x);
    assert_eq!(value(ActivationOp::Sigmoid, 0.0), 0.5);
    assert_eq!(value(ActivationOp::Sigmoid, f64::INFINITY), 1.0);
    assert_eq!(value(ActivationOp::Sigmoid, f64::NEG_INFINITY), 0.0);
    assert_eq!(value(ActivationOp::Silu, 0.0), 0.0);
    assert_eq!(value(ActivationOp::Silu, f64::INFINITY), f64::INFINITY);
    assert_eq!(value(ActivationOp::Gelu, 0.0), 0.0);
    assert_eq!(value(ActivationOp::GeluTanh, 0.0), 0.0);
    assert_eq!(value(ActivationOp::Softplus, f64::INFINITY), f64::INFINITY);
    assert_eq!(value(ActivationOp::Softplus, f64::NEG_INFINITY), 0.0);
    assert_eq!(value(ActivationOp::Softplus, 0.0), std::f64::consts::LN_2);
}

/// The ops each fused plan must contain: the fused region carries the whole formula, so
/// no intermediate is a separate materialized operation.
#[test]
fn every_plan_is_one_fused_region_holding_its_whole_formula() {
    let expected: [(ActivationOp, &[FusionOp], usize); 5] = [
        (
            ActivationOp::Sigmoid,
            &[FusionOp::Gt, FusionOp::Select, FusionOp::Exp, FusionOp::Div],
            7,
        ),
        (
            ActivationOp::Silu,
            &[FusionOp::Gt, FusionOp::Select, FusionOp::Exp, FusionOp::Div],
            8,
        ),
        (ActivationOp::Softplus, &[FusionOp::Log1p, FusionOp::Max], 6),
        (ActivationOp::Gelu, &[FusionOp::Erf], 5),
        (ActivationOp::GeluTanh, &[FusionOp::Tanh], 9),
    ];
    for (op, required, count) in expected {
        for dtype in [t4a_cuda_kernels::DType::F32, t4a_cuda_kernels::DType::F64] {
            let plan = activation_plan(op, dtype);
            assert_eq!(plan.inputs, 1, "{op:?}");
            assert_eq!(plan.instructions.len(), count, "{op:?}");
            assert_eq!(
                plan.outputs,
                vec![FusionOperand::Value(count as u32 - 1)],
                "{op:?}"
            );
            for needed in required {
                assert!(
                    plan.instructions.iter().any(|i| i.op == *needed),
                    "{op:?} lacks {needed:?}"
                );
            }
            // Constants and masks are in the region, not operands supplied by the caller.
            let uses_const = plan
                .instructions
                .iter()
                .flat_map(|i| &i.operands)
                .any(|o| matches!(o, FusionOperand::Const(_)));
            assert_eq!(uses_const, op != ActivationOp::Softplus, "{op:?}");
            // The real emitter accepts the plan and produces exactly one kernel entry.
            let emitted = emit_fusion(&plan).expect("the catalogue emitter accepts the plan");
            let manifest = emitted.manifest();
            assert_eq!((manifest.inputs, manifest.outputs), (1, 1), "{op:?}");
        }
    }
}
