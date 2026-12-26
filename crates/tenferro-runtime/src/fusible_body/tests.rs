use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::{ExtensionShapeContext, ShapeExtent, SymDim};
use tenferro_tensor::backend::{
    ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan, TensorFusion,
};
use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
use tenferro_tensor::{DType, Tensor, TensorRead};

use super::*;
use crate::exec::ExecProgram;
use crate::segment::{build_elementwise_fusion_plan, segment_exec_program, Segment};

/// An extension whose body is whatever plan the test hands it.
#[derive(Clone, Debug)]
pub(crate) struct BodyExt {
    pub(crate) inputs: usize,
    pub(crate) body: Option<FusibleBody>,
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
    fn fusible_elementwise_body(&self, dtype: DType) -> Option<FusibleBody> {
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

/// The same chain as [`unary_body`], built as an extension builds it.
pub(crate) fn unary_fusible(ops: &[FusibleOp]) -> FusibleBody {
    let mut body = FusibleBody::builder(DType::F64, 1);
    let mut value = body.input(0).unwrap();
    for &op in ops {
        value = body.apply(op, &[value]).unwrap();
    }
    body.finish(&[value]).unwrap()
}

/// One operation on `arity` F64 inputs.
fn one_op(op: FusibleOp, arity: usize) -> FusibleBody {
    let mut body = FusibleBody::builder(DType::F64, arity);
    let operands = (0..arity)
        .map(|index| body.input(index).unwrap())
        .collect::<Vec<_>>();
    let value = body.apply(op, &operands).unwrap();
    body.finish(&[value]).unwrap()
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

pub(crate) fn ext(body: Option<FusibleBody>, inputs: Vec<usize>, output: usize) -> ExecInstruction {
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
    let body = unary_fusible(&[FusibleOp::Tanh, FusibleOp::Exp]);
    let program = program(
        vec![
            inst(ExecOp::Negate, vec![0], 1),
            ext(Some(body), vec![1], 2),
            inst(ExecOp::Abs, vec![2], 3),
        ],
        vec![3],
        4,
    );
    let segments = segment_exec_program(&program, None);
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
    // The region plan carries no trace of the builder: it is the hand-written
    // program, so plan identity (and every cache keyed on it) is unchanged.
    let direct = ElementwiseFusionPlan::new(
        DType::F64,
        1,
        vec![4],
        [
            ElementwiseFusionOp::Negate,
            ElementwiseFusionOp::Tanh,
            ElementwiseFusionOp::Exp,
            ElementwiseFusionOp::Abs,
        ]
        .into_iter()
        .enumerate()
        .map(|(value, op)| ElementwiseFusionInst::new(op, vec![value]))
        .collect(),
    );
    assert_eq!(plan, direct);
}

#[test]
fn spliced_extension_output_read_later_stays_a_region_output() {
    let body = unary_fusible(&[FusibleOp::Tanh]);
    let program = program(
        vec![
            inst(ExecOp::Negate, vec![0], 1),
            ext(Some(body), vec![1], 2),
            inst(ExecOp::Abs, vec![2], 3),
        ],
        vec![2, 3],
        4,
    );
    let segments = segment_exec_program(&program, None);
    let [Segment::Fused { output_slots, .. }] = segments.as_slice() else {
        panic!("expected one fused segment, got {segments:?}");
    };
    assert_eq!(output_slots, &[2, 3]);
}

/// Bodies that do not match a one-input, one-output F64 extension.
fn mismatched_bodies() -> Vec<FusibleBody> {
    let mut two_outputs = FusibleBody::builder(DType::F64, 1);
    let x = two_outputs.input(0).unwrap();
    let mut other_dtype = FusibleBody::builder(DType::F32, 1);
    let y = other_dtype.input(0).unwrap();
    vec![
        // Wrong input count.
        one_op(FusibleOp::Add, 2),
        // Two outputs for a one-output extension.
        two_outputs.finish(&[x, x]).unwrap(),
        // Another dtype.
        other_dtype.finish(&[y]).unwrap(),
    ]
}

/// An extension that hands out `body` whatever dtype is requested.
#[derive(Debug)]
struct AnyDtype(BodyExt);

impl ExtensionOp for AnyDtype {
    fn family_id(&self) -> &'static str {
        "tenferro-runtime-tests.any-dtype.v1"
    }
    fn payload_hash(&self, state: &mut dyn Hasher) {
        self.0.payload_hash(state);
    }
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }
    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(AnyDtype(self.0.clone()))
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
        self.0.infer_output_meta(ctx)
    }
    fn fusible_elementwise_body(&self, _dtype: DType) -> Option<FusibleBody> {
        self.0.body.clone()
    }
}

#[test]
fn extension_without_a_matching_body_stays_an_ffi_boundary() {
    let mut engine = CpuEngine::serial();
    let x = tensor(&[0.0, 1.0]);
    let bodies = mismatched_bodies().into_iter().map(Some);
    for body in [None].into_iter().chain(bodies) {
        let op = AnyDtype(BodyExt {
            inputs: 1,
            body: body.clone(),
        });
        let error = execute_fusible_body(&op, &[TensorRead::from_tensor(&x)], &mut engine);
        assert!(error.is_err(), "{body:?}");
        let extension = inst(ExecOp::Extension(Arc::new(op)), vec![1], 2);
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
        let segments = segment_exec_program(&program, None);
        assert!(
            segments
                .iter()
                .any(|segment| matches!(segment, Segment::Ffi)),
            "{body:?}: {segments:?}"
        );
    }
}

/// Every public operation, run through a built body and through the directly
/// constructed backend program, gives the same bits.
#[test]
fn built_bodies_match_the_direct_plans_bit_for_bit() {
    use ElementwiseFusionOp as P;
    use FusibleOp as F;
    let cases = [
        (F::Add, P::Add, 2),
        (F::Subtract, P::Subtract, 2),
        (F::Multiply, P::Multiply, 2),
        (F::Negate, P::Negate, 1),
        (F::Conj, P::Conj, 1),
        (F::Divide, P::Divide, 2),
        (F::Remainder, P::Remainder, 2),
        (F::Abs, P::Abs, 1),
        (F::Maximum, P::Maximum, 2),
        (F::Minimum, P::Minimum, 2),
        (F::Clamp, P::Clamp, 3),
        (F::Exp, P::Exp, 1),
        (F::Log, P::Log, 1),
        (F::Sin, P::Sin, 1),
        (F::Cos, P::Cos, 1),
        (F::Tanh, P::Tanh, 1),
        (F::Sqrt, P::Sqrt, 1),
        (F::Rsqrt, P::Rsqrt, 1),
        (F::Pow, P::Pow, 2),
        (F::Expm1, P::Expm1, 1),
        (F::Log1p, P::Log1p, 1),
        (F::Erf, P::Erf, 1),
        (F::Erfc, P::Erfc, 1),
        (F::Xlogy, P::Xlogy, 2),
        (F::Sigmoid, P::Sigmoid, 1),
        (F::Silu, P::Silu, 1),
        (F::Softplus, P::Softplus, 1),
        (F::Gelu, P::Gelu, 1),
        (F::GeluTanh, P::GeluTanh, 1),
    ];
    let mut engine = CpuEngine::serial();
    let operands = [
        tensor(&[0.25, 0.5, 1.5, 2.0]),
        tensor(&[1.25, 0.75, 0.5, 3.0]),
        tensor(&[0.5, 0.5, 1.0, 1.0]),
    ];
    for (public, private, arity) in cases {
        let reads = operands[..arity]
            .iter()
            .map(TensorRead::from_tensor)
            .collect::<Vec<_>>();
        let op = BodyExt {
            inputs: arity,
            body: Some(one_op(public, arity)),
        };
        let built = execute_fusible_body(&op, &reads, &mut engine).unwrap();
        let plan = ElementwiseFusionPlan::new(
            DType::F64,
            arity,
            vec![arity],
            vec![ElementwiseFusionInst::new(private, (0..arity).collect())],
        );
        let direct = evaluate_elementwise_plan(&mut engine, &reads, &plan).unwrap();
        assert_eq!(bits(&built[0]), bits(&direct[0]), "{public:?}");
    }
}

/// `(x + y) * x` and `tanh(x + y)`: two instructions deep, two outputs, run
/// fused (above the CPU floor) and per op.
#[test]
fn multi_output_body_matches_the_direct_plan_bit_for_bit() {
    let mut body = FusibleBody::builder(DType::F64, 2);
    let (x, y) = (body.input(0).unwrap(), body.input(1).unwrap());
    let sum = body.apply(FusibleOp::Add, &[x, y]).unwrap();
    let product = body.apply(FusibleOp::Multiply, &[sum, x]).unwrap();
    let tanh = body.apply(FusibleOp::Tanh, &[sum]).unwrap();
    let body = body.finish(&[product, tanh]).unwrap();
    let direct = ElementwiseFusionPlan::new(
        DType::F64,
        2,
        vec![3, 4],
        vec![
            ElementwiseFusionInst::new(ElementwiseFusionOp::Add, vec![0, 1]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Multiply, vec![2, 0]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Tanh, vec![2]),
        ],
    );
    assert_eq!(ElementwiseFusionPlan::from(body.clone()), direct);
    let mut engine = CpuEngine::serial();
    for len in [1000, 32 * 1024] {
        let a = tensor(&(0..len).map(|i| (i % 11) as f64 * 0.3).collect::<Vec<_>>());
        let b = tensor(&(0..len).map(|i| (i % 7) as f64 * -0.2).collect::<Vec<_>>());
        let reads = [TensorRead::from_tensor(&a), TensorRead::from_tensor(&b)];
        let built = evaluate_elementwise_plan(&mut engine, &reads, &body.clone().into()).unwrap();
        let expected = evaluate_elementwise_plan(&mut engine, &reads, &direct).unwrap();
        assert_eq!(built.len(), 2);
        for (built, expected) in built.iter().zip(&expected) {
            assert_eq!(bits(built), bits(expected), "len {len}");
        }
    }
}

/// The builder leaves dtype support to the kernels.
#[test]
fn unsupported_kernel_dtype_is_reported_at_execution() {
    let mut body = FusibleBody::builder(DType::I32, 1);
    let x = body.input(0).unwrap();
    let y = body.apply(FusibleOp::Exp, &[x]).unwrap();
    let op = BodyExt {
        inputs: 1,
        body: Some(body.finish(&[y]).unwrap()),
    };
    let x = Tensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap();
    let mut engine = CpuEngine::serial();
    assert!(execute_fusible_body(&op, &[TensorRead::from_tensor(&x)], &mut engine).is_err());
}

#[test]
fn extension_reading_a_folded_view_is_not_spliced() {
    let mut extension = ext(Some(unary_fusible(&[FusibleOp::Exp])), vec![1], 2);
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
        body: Some(unary_fusible(&[FusibleOp::Exp])),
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
