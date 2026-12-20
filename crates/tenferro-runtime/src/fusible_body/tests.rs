use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::{ExtensionShapeContext, ShapeExtent, SymDim};
use tenferro_tensor::backend::{
    ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan, TensorFusion,
};
use tenferro_tensor::{DType, Tensor, TensorRead};

use super::*;
use crate::exec::ExecProgram;
use crate::segment::{build_elementwise_fusion_plan, segment_exec_program, Segment};

/// An extension whose body is whatever plan the test hands it.
#[derive(Clone, Debug)]
pub(crate) struct BodyExt {
    pub(crate) inputs: usize,
    pub(crate) body: Option<ElementwiseFusionPlan>,
}

impl ExtensionOp for BodyExt {
    fn family_id(&self) -> &'static str {
        "tenferro-runtime-tests.body.v1"
    }
    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_usize(self.inputs);
    }
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other.inputs == self.inputs && other.body == self.body)
    }
    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn input_count(&self) -> usize {
        self.inputs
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
    fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
        self.body.clone().filter(|body| body.dtype() == dtype)
    }
}

pub(crate) fn unary_body(ops: &[ElementwiseFusionOp]) -> ElementwiseFusionPlan {
    let insts = ops
        .iter()
        .enumerate()
        .map(|(index, &op)| ElementwiseFusionInst::new(op, vec![index]))
        .collect::<Vec<_>>();
    ElementwiseFusionPlan::new(DType::F64, 1, vec![ops.len()], insts)
}

pub(crate) fn inst(op: ExecOp, inputs: Vec<usize>, output: usize) -> ExecInstruction {
    let shape = vec![DimExpr::Const(4)];
    ExecInstruction {
        op,
        semantic_operation_index: None,
        last_use: vec![false; inputs.len()],
        input_slots: inputs,
        output_slots: vec![output],
        dtype: DType::F64,
        output_shapes: vec![shape.clone()].into_iter().collect(),
        output_extents: vec![shape.into_iter().map(ShapeExtent::exact).collect()]
            .into_iter()
            .collect(),
        input_views: Vec::new(),
        effectful: false,
    }
}

pub(crate) fn ext(
    body: Option<ElementwiseFusionPlan>,
    inputs: Vec<usize>,
    output: usize,
) -> ExecInstruction {
    inst(
        ExecOp::Extension(Arc::new(BodyExt {
            inputs: inputs.len(),
            body,
        })),
        inputs,
        output,
    )
}

fn program(instructions: Vec<ExecInstruction>, outputs: Vec<usize>, n_slots: usize) -> ExecProgram {
    ExecProgram {
        instructions,
        input_slots: vec![0],
        output_slots: outputs,
        n_slots,
        shape_guards: Vec::new(),
    }
}

#[test]
fn extension_with_body_joins_the_elementwise_segment_and_is_spliced() {
    let body = unary_body(&[ElementwiseFusionOp::Tanh, ElementwiseFusionOp::Exp]);
    let program = program(
        vec![
            inst(ExecOp::Negate, vec![0], 1),
            ext(Some(body), vec![1], 2),
            inst(ExecOp::Abs, vec![2], 3),
        ],
        vec![3],
        4,
    );
    let segments = segment_exec_program(&program);
    let [Segment::Fused {
        instructions,
        input_slots,
        output_slots,
        ..
    }] = segments.as_slice()
    else {
        panic!("expected one fused segment, got {segments:?}");
    };
    assert_eq!(instructions.len(), 3);
    let plan = build_elementwise_fusion_plan(instructions, input_slots, output_slots).unwrap();
    let ops = plan.ops().iter().map(|inst| inst.op()).collect::<Vec<_>>();
    assert_eq!(
        ops,
        [
            ElementwiseFusionOp::Negate,
            ElementwiseFusionOp::Tanh,
            ElementwiseFusionOp::Exp,
            ElementwiseFusionOp::Abs,
        ]
    );
    // Values renumber through the body: neg -> 1, tanh(1) -> 2, exp(2) -> 3, abs(3) -> 4.
    let inputs = plan
        .ops()
        .iter()
        .map(|inst| inst.inputs().to_vec())
        .collect::<Vec<_>>();
    assert_eq!(inputs, [vec![0], vec![1], vec![2], vec![3]]);
    assert_eq!(plan.outputs(), &[4]);
}

#[test]
fn spliced_extension_output_read_later_stays_a_region_output() {
    let body = unary_body(&[ElementwiseFusionOp::Tanh]);
    let program = program(
        vec![
            inst(ExecOp::Negate, vec![0], 1),
            ext(Some(body), vec![1], 2),
            inst(ExecOp::Abs, vec![2], 3),
        ],
        vec![2, 3],
        4,
    );
    let segments = segment_exec_program(&program);
    let [Segment::Fused { output_slots, .. }] = segments.as_slice() else {
        panic!("expected one fused segment, got {segments:?}");
    };
    assert_eq!(output_slots, &[2, 3]);
}

#[test]
fn extension_without_a_well_formed_body_stays_an_ffi_boundary() {
    let malformed = [
        // Reads a value that is not defined yet.
        ElementwiseFusionPlan::new(
            DType::F64,
            1,
            vec![1],
            vec![ElementwiseFusionInst::new(
                ElementwiseFusionOp::Exp,
                vec![1],
            )],
        ),
        // Wrong input count.
        ElementwiseFusionPlan::new(
            DType::F64,
            2,
            vec![2],
            vec![ElementwiseFusionInst::new(
                ElementwiseFusionOp::Add,
                vec![0, 1],
            )],
        ),
        // Output past the last value.
        ElementwiseFusionPlan::new(DType::F64, 1, vec![3], Vec::new()),
        // Two outputs for a one-output extension.
        ElementwiseFusionPlan::new(DType::F64, 1, vec![0, 0], Vec::new()),
        // A non-identity input view.
        ElementwiseFusionPlan::with_input_views(
            DType::F64,
            vec![
                tenferro_tensor::backend::ElementwiseFusionInputView::broadcast_in_dim(
                    vec![4],
                    vec![0],
                ),
            ],
            vec![0],
            Vec::new(),
        ),
        // Another dtype.
        ElementwiseFusionPlan::new(DType::F32, 1, vec![0], Vec::new()),
    ];
    for body in [None].into_iter().chain(malformed.into_iter().map(Some)) {
        let extension = ext(body.clone(), vec![1], 2);
        assert!(spliceable_extension_body(&extension).is_none(), "{body:?}");
        let program = program(
            vec![
                inst(ExecOp::Negate, vec![0], 1),
                extension,
                inst(ExecOp::Abs, vec![2], 3),
            ],
            vec![3],
            4,
        );
        let segments = segment_exec_program(&program);
        assert!(
            segments
                .iter()
                .any(|segment| matches!(segment, Segment::Ffi)),
            "{body:?}: {segments:?}"
        );
    }
}

#[test]
fn extension_reading_a_folded_view_is_not_spliced() {
    let mut extension = ext(Some(unary_body(&[ElementwiseFusionOp::Exp])), vec![1], 2);
    extension.input_views = vec![(0, crate::exec::InputView::Transpose { perm: vec![0] })];
    assert!(spliceable_extension_body(&extension).is_none());
}

fn tensor(values: &[f64]) -> Tensor {
    Tensor::from_vec_col_major(vec![values.len()], values.to_vec()).unwrap()
}

#[test]
fn execute_fusible_body_validates_its_inputs() {
    let mut engine = CpuEngine::serial();
    let op = BodyExt {
        inputs: 1,
        body: Some(unary_body(&[ElementwiseFusionOp::Exp])),
    };
    let x = tensor(&[0.0, 1.0]);
    let read = TensorRead::from_tensor(&x);
    assert!(execute_fusible_body(&op, &[], &mut engine).is_err());
    assert!(execute_fusible_body(&op, &[read.clone(), read.clone()], &mut engine).is_err());
    let none = BodyExt {
        inputs: 1,
        body: None,
    };
    assert!(execute_fusible_body(&none, std::slice::from_ref(&read), &mut engine).is_err());
    let two = BodyExt {
        inputs: 2,
        body: None,
    };
    let x32 = Tensor::from_vec_col_major(vec![2], vec![0.0_f32, 1.0]).unwrap();
    assert!(execute_fusible_body(
        &two,
        &[read.clone(), TensorRead::from_tensor(&x32)],
        &mut engine
    )
    .is_err());
    let y = execute_fusible_body(&op, &[read], &mut engine).unwrap();
    assert_eq!(y[0].as_slice::<f64>().unwrap(), &[1.0, 1.0_f64.exp()]);
}

type UnaryKernel = fn(&mut dyn Engine, TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
type BinaryKernel =
    fn(&mut dyn Engine, TensorRead<'_>, TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;

/// Every op the per-op path maps runs through the engine entry the core
/// executor uses, so it agrees bitwise with that entry.
#[test]
fn per_op_path_matches_the_core_kernels() {
    let mut cpu = CpuEngine::serial();
    let engine: &mut dyn Engine = &mut cpu;
    let x = tensor(&[0.25, 0.5, 1.5, 2.0]);
    let y = tensor(&[1.25, 0.75, 0.5, 3.0]);
    let z = tensor(&[0.5, 0.5, 1.0, 1.0]);
    let reads = [
        TensorRead::from_tensor(&x),
        TensorRead::from_tensor(&y),
        TensorRead::from_tensor(&z),
    ];
    let unary: [(ElementwiseFusionOp, UnaryKernel); 18] = [
        (ElementwiseFusionOp::Negate, |e, a| e.neg_read(a)),
        (ElementwiseFusionOp::Conj, |e, a| e.conj_read(a)),
        (ElementwiseFusionOp::Abs, |e, a| e.abs_read(a)),
        (ElementwiseFusionOp::Exp, |e, a| e.exp_read(a)),
        (ElementwiseFusionOp::Log, |e, a| e.log_read(a)),
        (ElementwiseFusionOp::Sin, |e, a| e.sin_read(a)),
        (ElementwiseFusionOp::Cos, |e, a| e.cos_read(a)),
        (ElementwiseFusionOp::Tanh, |e, a| e.tanh_read(a)),
        (ElementwiseFusionOp::Sqrt, |e, a| e.sqrt_read(a)),
        (ElementwiseFusionOp::Rsqrt, |e, a| e.rsqrt_read(a)),
        (ElementwiseFusionOp::Expm1, |e, a| e.expm1_read(a)),
        (ElementwiseFusionOp::Log1p, |e, a| e.log1p_read(a)),
        (ElementwiseFusionOp::Erf, |e, a| e.erf_read(a)),
        (ElementwiseFusionOp::Erfc, |e, a| e.erfc_read(a)),
        (ElementwiseFusionOp::Sigmoid, |e, a| {
            e.activation_read(ActivationOp::Sigmoid, a)
        }),
        (ElementwiseFusionOp::Silu, |e, a| {
            e.activation_read(ActivationOp::Silu, a)
        }),
        (ElementwiseFusionOp::Softplus, |e, a| {
            e.activation_read(ActivationOp::Softplus, a)
        }),
        (ElementwiseFusionOp::GeluTanh, |e, a| {
            e.activation_read(ActivationOp::GeluTanh, a)
        }),
    ];
    for (op, reference) in unary {
        let got = apply_elementwise_op(engine, op, &reads[..1]).unwrap();
        let want = reference(engine, reads[0].clone()).unwrap();
        assert_eq!(bits(&got), bits(&want), "{op:?}");
    }
    let gelu = apply_elementwise_op(engine, ElementwiseFusionOp::Gelu, &reads[..1]).unwrap();
    let want = engine
        .activation_read(ActivationOp::Gelu, reads[0].clone())
        .unwrap();
    assert_eq!(bits(&gelu), bits(&want));
    let binary: [(ElementwiseFusionOp, BinaryKernel); 9] = [
        (ElementwiseFusionOp::Add, |e, a, b| e.add_read(a, b)),
        (ElementwiseFusionOp::Subtract, |e, a, b| e.sub_read(a, b)),
        (ElementwiseFusionOp::Multiply, |e, a, b| e.mul_read(a, b)),
        (ElementwiseFusionOp::Divide, |e, a, b| e.div_read(a, b)),
        (ElementwiseFusionOp::Remainder, |e, a, b| e.rem_read(a, b)),
        (ElementwiseFusionOp::Maximum, |e, a, b| e.maximum_read(a, b)),
        (ElementwiseFusionOp::Minimum, |e, a, b| e.minimum_read(a, b)),
        (ElementwiseFusionOp::Pow, |e, a, b| e.pow_read(a, b)),
        (ElementwiseFusionOp::Xlogy, |e, a, b| e.xlogy_read(a, b)),
    ];
    for (op, reference) in binary {
        let got = apply_elementwise_op(engine, op, &reads[..2]).unwrap();
        let want = reference(engine, reads[0].clone(), reads[1].clone()).unwrap();
        assert_eq!(bits(&got), bits(&want), "{op:?}");
    }
    let got = apply_elementwise_op(engine, ElementwiseFusionOp::Clamp, &reads).unwrap();
    let want = engine
        .clamp_read(reads[0].clone(), reads[1].clone(), reads[2].clone())
        .unwrap();
    assert_eq!(bits(&got), bits(&want));
    // A missing operand is a typed error, not a panic.
    assert!(apply_elementwise_op(engine, ElementwiseFusionOp::Add, &reads[..1]).is_err());
}

#[test]
fn per_op_outputs_may_repeat_a_value_or_name_an_input() {
    let mut engine = CpuEngine::serial();
    let plan = ElementwiseFusionPlan::new(
        DType::F64,
        1,
        vec![1, 0, 1],
        vec![ElementwiseFusionInst::new(
            ElementwiseFusionOp::Negate,
            vec![0],
        )],
    );
    let x = tensor(&[1.0, -2.0]);
    let outputs =
        evaluate_elementwise_plan(&mut engine, &[TensorRead::from_tensor(&x)], &plan).unwrap();
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0].as_slice::<f64>().unwrap(), &[-1.0, 2.0]);
    assert_eq!(outputs[1].as_slice::<f64>().unwrap(), &[1.0, -2.0]);
    assert_eq!(outputs[2].as_slice::<f64>().unwrap(), &[-1.0, 2.0]);
}

pub(crate) fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// A one-op body run standalone agrees bitwise with the same op inside a
/// longer fused plan (tenferro-rs#3182). strided-fused replays a lone unary
/// op with a scalar kernel and a longer plan with `elem-simd-math`, so the
/// standalone path must not hand a one-op plan to the fused executor.
#[test]
fn one_op_body_standalone_matches_the_op_inside_a_fused_plan() {
    // Above the CPU fused executor's 16 Ki-element floor.
    let len = 32 * 1024;
    let positive = (0..len)
        .map(|index| 0.05 + (index as f64 / len as f64) * 3.0 + 1.0e-3 * (index % 7) as f64)
        .collect::<Vec<_>>();
    let negated = positive.iter().map(|value| -value).collect::<Vec<_>>();
    let x = Tensor::from_vec_col_major(vec![len], positive).unwrap();
    let minus_x = Tensor::from_vec_col_major(vec![len], negated).unwrap();
    let mut engine = CpuEngine::serial();
    for op in [
        ElementwiseFusionOp::Exp,
        ElementwiseFusionOp::Log,
        ElementwiseFusionOp::Sin,
        ElementwiseFusionOp::Cos,
        ElementwiseFusionOp::Tanh,
        ElementwiseFusionOp::Expm1,
        ElementwiseFusionOp::Sqrt,
    ] {
        // `Log1p` is left out: strided-fused 0.18's chunk table has no
        // `elem-simd-math` `log1p`, so a fused plan evaluates it with scalar
        // `f64::ln_1p` while the core kernel uses `elem-simd-math`; that gap is
        // upstream and also separates a core `log1p` region from the per-op
        // path (spec `docs/spec/extension-op.md` Section 4).
        let standalone = evaluate_elementwise_plan(
            &mut engine,
            &[TensorRead::from_tensor(&x)],
            &unary_body(&[op]),
        )
        .unwrap()
        .remove(0);
        // `neg(-x)` is exact, so the op reads the same operand inside a
        // two-op plan, which the fused executor runs as one region.
        let spliced = engine
            .execute_elementwise_fusion(
                &[&minus_x],
                &unary_body(&[ElementwiseFusionOp::Negate, op]),
            )
            .unwrap()
            .expect("the CPU engine fuses a two-op plan above its floor")
            .remove(0);
        assert_eq!(bits(&standalone), bits(&spliced), "{op:?}");
    }
}
