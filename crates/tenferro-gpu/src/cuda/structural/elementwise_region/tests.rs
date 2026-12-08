//! The elementwise region path: its translation, its launch count and its bit identity.
//!
//! The translation tests run anywhere (they never touch a device). The launch and bit-identity
//! tests need a CUDA device, so they are ignored by default: run them with
//! `cargo test -p tenferro-gpu --features cuda --lib elementwise_region -- --ignored`.

use std::fmt::Debug;

use tenferro_tensor::backend::{
    ElementwiseFusionInputView, ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan,
};
use tenferro_tensor::{
    DType, Tensor, TensorAnalytic as _, TensorElementwise as _, TensorFusion as _, TensorRead,
    TensorScalar, TypedTensor,
};

use super::{fusion_plan, region_shape};
use crate::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};

/// One instruction of a runtime region reading `inputs` values.
fn inst(op: ElementwiseFusionOp, inputs: Vec<usize>) -> ElementwiseFusionInst {
    ElementwiseFusionInst::new(op, inputs)
}

/// Run the region hook: the engine's [`TensorFusion`] entry, exactly as the runtime calls it.
fn execute(
    engine: &mut CudaEngine,
    inputs: &[&Tensor],
    plan: &ElementwiseFusionPlan,
) -> tenferro_tensor::Result<Option<Vec<Tensor>>> {
    engine.execute_elementwise_fusion(inputs, plan)
}

/// Kernel launches this engine's runtime has admitted so far.
///
/// The runtime's own counter (`Stats.retirement.launches`), incremented once per `cuLaunchKernel`
/// it admits, so it counts every launch of every family — the per-operation entries and the
/// emitted fusion entry alike — and nothing else (#2972).
fn launches(engine: &CudaEngine) -> u64 {
    engine.runtime().stats().retirement.launches
}

fn engine() -> Option<CudaEngine> {
    if !gpu_available() {
        return None;
    }
    Some(CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("CUDA engine"))
}

fn device<T: TensorScalar>(engine: &CudaEngine, shape: Vec<usize>, data: Vec<T>) -> Tensor {
    let host = Tensor::from_typed(
        TypedTensor::<T>::from_vec_col_major(shape, data).expect("col-major host tensor"),
    );
    upload_tensor(engine.runtime(), &host).expect("upload")
}

/// A tensor read for one of the per-operation entries: the fallback's own input.
fn operand(tensor: &Tensor) -> TensorRead<'_> {
    TensorRead::from_tensor(tensor)
}

/// A device tensor of `len` elements whose values stay inside `[low, high]`.
fn ramp<T: Sample>(engine: &CudaEngine, len: usize, low: f64, high: f64) -> Tensor {
    let values: Vec<T> = (0..len)
        .map(|index| {
            let position = index as f64 / (len.max(2) - 1) as f64;
            T::sample(low + (high - low) * position)
        })
        .collect();
    device(engine, vec![len], values)
}

fn read<T: TensorScalar>(engine: &CudaEngine, tensor: &Tensor) -> Vec<T> {
    let host = download_tensor(engine.runtime(), tensor).expect("download");
    host.as_slice::<T>().expect("payload").to_vec()
}

/// A value's exact bit pattern, so a comparison is bit identity and not an epsilon.
trait Bits: TensorScalar + Debug {
    fn bits(self) -> u64;
}

impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

/// A real payload the tests can build an input of.
trait Sample: Bits {
    fn sample(value: f64) -> Self;
}

impl Sample for f32 {
    fn sample(value: f64) -> Self {
        value as f32
    }
}

impl Sample for f64 {
    fn sample(value: f64) -> Self {
        value
    }
}

/// Assert `fused` holds the same bits as `fallback`, element by element.
fn assert_same_bits<T: Bits>(engine: &CudaEngine, fused: &Tensor, fallback: &Tensor, what: &str) {
    let fused_values: Vec<T> = read(engine, fused);
    let fallback_values: Vec<T> = read(engine, fallback);
    assert_eq!(
        fused_values.len(),
        fallback_values.len(),
        "{what}: the two paths produced a different element count"
    );
    for (index, (fused, fallback)) in fused_values.iter().zip(&fallback_values).enumerate() {
        assert_eq!(
            fused.bits(),
            fallback.bits(),
            "{what}: element {index} is {fused:?} fused and {fallback:?} per-operation"
        );
    }
    assert!(
        !fused_values.is_empty(),
        "{what}: the region produced no element to compare"
    );
}

// ---------------------------------------------------------------------------------------------
// Translation: what the vocabulary covers, and what it declines.
// ---------------------------------------------------------------------------------------------

/// Every op that has an instruction translates to it, one instruction each.
#[test]
fn the_covered_vocabulary_is_one_instruction_per_op() {
    let covered = [
        (ElementwiseFusionOp::Add, "add"),
        (ElementwiseFusionOp::Subtract, "subtract"),
        (ElementwiseFusionOp::Multiply, "multiply"),
        (ElementwiseFusionOp::Negate, "negate"),
        (ElementwiseFusionOp::Divide, "divide"),
        (ElementwiseFusionOp::Abs, "abs"),
        (ElementwiseFusionOp::Maximum, "maximum"),
        (ElementwiseFusionOp::Minimum, "minimum"),
        (ElementwiseFusionOp::Clamp, "clamp"),
        (ElementwiseFusionOp::Exp, "exp"),
        (ElementwiseFusionOp::Log, "log"),
        (ElementwiseFusionOp::Sin, "sin"),
        (ElementwiseFusionOp::Cos, "cos"),
        (ElementwiseFusionOp::Tanh, "tanh"),
        (ElementwiseFusionOp::Sqrt, "sqrt"),
        (ElementwiseFusionOp::Rsqrt, "rsqrt"),
        (ElementwiseFusionOp::Pow, "pow"),
        (ElementwiseFusionOp::Expm1, "expm1"),
        (ElementwiseFusionOp::Log1p, "log1p"),
        (ElementwiseFusionOp::Erf, "erf"),
    ];
    for dtype in [DType::F32, DType::F64] {
        for (op, label) in covered {
            // As many inputs as the op takes, all of them region inputs.
            let arity = match op {
                ElementwiseFusionOp::Negate
                | ElementwiseFusionOp::Abs
                | ElementwiseFusionOp::Exp
                | ElementwiseFusionOp::Log
                | ElementwiseFusionOp::Sin
                | ElementwiseFusionOp::Cos
                | ElementwiseFusionOp::Tanh
                | ElementwiseFusionOp::Sqrt
                | ElementwiseFusionOp::Rsqrt
                | ElementwiseFusionOp::Expm1
                | ElementwiseFusionOp::Log1p
                | ElementwiseFusionOp::Erf => 1,
                ElementwiseFusionOp::Clamp => 3,
                _ => 2,
            };
            let plan = ElementwiseFusionPlan::new(
                dtype,
                arity,
                vec![arity],
                vec![inst(op, (0..arity).collect())],
            );
            let fusion = fusion_plan(&plan)
                .unwrap_or_else(|| panic!("{label} on {dtype:?} is in the covered vocabulary"));
            assert!(
                !fusion.instructions.is_empty(),
                "{label}: the region emitted no instruction"
            );
            assert_eq!(
                fusion.outputs.len(),
                1,
                "{label}: the region's live-out has to be its one output"
            );
            // The catalogue's own emitter accepts what the translation produced: the source it
            // prints renders every instruction through the same `abi.cuh` helpers the
            // per-operation entries use.
            let source = t4a_cuda_kernels::fusion::emit_fusion(&fusion)
                .unwrap_or_else(|error| panic!("{label} on {dtype:?}: {error}"))
                .source()
                .to_owned();
            assert!(
                source.contains("t4a_fused_elementwise"),
                "{label}: the emitter has to write the fusion entry"
            );
        }
    }
}

/// `subtract` is the vocabulary's `neg` followed by its `add`.
#[test]
fn subtraction_is_emitted_as_a_negation_and_an_addition() {
    use t4a_cuda_kernels::fusion::{FusionOp, FusionOperand};

    let plan = ElementwiseFusionPlan::new(
        DType::F64,
        2,
        vec![2],
        vec![inst(ElementwiseFusionOp::Subtract, vec![0, 1])],
    );
    let fusion = fusion_plan(&plan).expect("subtract is covered");
    assert_eq!(fusion.instructions.len(), 2);
    assert_eq!(fusion.instructions[0].op, FusionOp::Neg);
    assert_eq!(
        fusion.instructions[0].operands,
        vec![FusionOperand::Input(1)]
    );
    assert_eq!(fusion.instructions[1].op, FusionOp::Add);
    assert_eq!(
        fusion.instructions[1].operands,
        vec![FusionOperand::Input(0), FusionOperand::Value(0)]
    );
    // Both instructions emit through the same helpers the per-operation entries use.
    let source = t4a_cuda_kernels::fusion::emit_fusion(&fusion)
        .expect("the emitter accepts the pair")
        .source()
        .to_owned();
    assert!(source.contains("t4a_cuda_neg("));
    assert!(source.contains("t4a_cuda_add("));
}

/// The ops without an instruction, and every dtype but `F32`/`F64`, decline.
#[test]
fn the_vocabulary_outside_the_emitter_declines() {
    for op in [ElementwiseFusionOp::Remainder, ElementwiseFusionOp::Conj] {
        let plan = ElementwiseFusionPlan::new(DType::F64, 1, vec![1], vec![inst(op, vec![0])]);
        assert!(
            fusion_plan(&plan).is_none(),
            "{op:?} has no instruction in the catalogue's vocabulary"
        );
    }
    for dtype in [DType::C32, DType::C64, DType::I32, DType::I64, DType::Bool] {
        let plan = ElementwiseFusionPlan::new(
            dtype,
            1,
            vec![1],
            vec![inst(ElementwiseFusionOp::Negate, vec![0])],
        );
        assert!(
            fusion_plan(&plan).is_none(),
            "{dtype:?} has no fused region on this path"
        );
    }
}

/// A `BroadcastInDim` input view, a non-topological operand, and an over-long region decline.
#[test]
fn a_region_the_entry_cannot_address_declines() {
    let broadcast = ElementwiseFusionPlan::with_input_views(
        DType::F64,
        vec![ElementwiseFusionInputView::broadcast_in_dim(
            vec![2, 3],
            vec![0],
        )],
        vec![1],
        vec![inst(ElementwiseFusionOp::Negate, vec![0])],
    );
    assert!(
        fusion_plan(&broadcast).is_none(),
        "the emitted entry reads one flat domain and takes no broadcast view"
    );

    // Value id 5 is neither an input nor an instruction this region has produced.
    let dangling = ElementwiseFusionPlan::new(
        DType::F64,
        1,
        vec![5],
        vec![inst(ElementwiseFusionOp::Negate, vec![5])],
    );
    assert!(
        fusion_plan(&dangling).is_none(),
        "an operand has to be produced before it is read"
    );

    // One instruction above the catalogue's budget.
    let mut ops = Vec::new();
    let mut value = 0usize;
    for _ in 0..=t4a_cuda_kernels::MAX_FUSION_INSTRUCTIONS {
        ops.push(inst(ElementwiseFusionOp::Negate, vec![value]));
        value += 1;
    }
    let overlong = ElementwiseFusionPlan::new(DType::F64, 1, vec![value], ops);
    assert!(
        fusion_plan(&overlong).is_none(),
        "a region above the emitter's instruction budget keeps the per-instruction path"
    );
}

/// A region's inputs have to share one shape, which is the shape of its output.
#[test]
fn region_shape_needs_every_input_to_share_it() {
    let a = Tensor::from_vec_col_major(vec![2, 3], vec![0.0f64; 6]).expect("host tensor");
    let b = Tensor::from_vec_col_major(vec![2, 3], vec![0.0f64; 6]).expect("host tensor");
    assert_eq!(region_shape(&[&a, &b]), Some(vec![2, 3]));
    let narrower = Tensor::from_vec_col_major(vec![2], vec![0.0f64; 2]).expect("host tensor");
    assert_eq!(region_shape(&[&a, &narrower]), None);
    assert_eq!(region_shape(&[]), None);
}

// ---------------------------------------------------------------------------------------------
// One launch per region, and the same bits as the per-instruction fallback.
// ---------------------------------------------------------------------------------------------

/// A covered region is one kernel launch, and the same ops one by one are one launch each.
///
/// The counter is the runtime's own (`Stats.retirement.launches`), which is why the second half
/// matters: it proves the metric sees the per-operation entries, so a fused region reporting one
/// launch is a reduction and not a counter that never moves.
#[test]
#[ignore = "requires CUDA"]
fn a_covered_region_is_one_launch() {
    let Some(mut engine) = engine() else { return };
    let len = 4096;
    let a = ramp::<f64>(&engine, len, 1.5, 2.5);
    let b = ramp::<f64>(&engine, len, 0.5, 1.5);
    let lower = ramp::<f64>(&engine, len, 0.1, 0.2);
    let upper = ramp::<f64>(&engine, len, 0.8, 0.9);

    // v4 = a * b; v5 = v4 + a; v6 = v5 - b; v7 = v6 / a; v8 = neg(v7); v9 = clamp(v8, lower, upper)
    let plan = ElementwiseFusionPlan::new(
        DType::F64,
        4,
        vec![9],
        vec![
            inst(ElementwiseFusionOp::Multiply, vec![0, 1]),
            inst(ElementwiseFusionOp::Add, vec![4, 0]),
            inst(ElementwiseFusionOp::Subtract, vec![5, 1]),
            inst(ElementwiseFusionOp::Divide, vec![6, 0]),
            inst(ElementwiseFusionOp::Negate, vec![7]),
            inst(ElementwiseFusionOp::Clamp, vec![8, 2, 3]),
        ],
    );

    let before = launches(&engine);
    let outputs = execute(&mut engine, &[&a, &b, &lower, &upper], &plan)
        .expect("a covered region does not fail")
        .expect("the region is in the covered vocabulary");
    let fused = launches(&engine) - before;
    assert_eq!(
        fused, 1,
        "six instructions in one region have to be one launch, not one per instruction"
    );
    assert_eq!(outputs.len(), 1);

    // The same six instructions, one per-operation entry each.
    let reference_before = launches(&engine);
    let v4 = engine
        .mul_read(operand(&a), operand(&b))
        .expect("per-operation multiply");
    let v5 = engine
        .add_read(operand(&v4), operand(&a))
        .expect("per-operation add");
    let v6 = engine
        .sub_read(operand(&v5), operand(&b))
        .expect("per-operation subtract");
    let v7 = engine
        .div_read(operand(&v6), operand(&a))
        .expect("per-operation divide");
    let v8 = engine.neg_read(operand(&v7)).expect("per-operation negate");
    let fallback = engine
        .clamp_read(operand(&v8), operand(&lower), operand(&upper))
        .expect("per-operation clamp");
    let per_operation = launches(&engine) - reference_before;
    assert_eq!(
        per_operation, 6,
        "one entry per instruction: the launch counter has to see them"
    );
    assert_same_bits::<f64>(
        &engine,
        &outputs[0],
        &fallback,
        "the region and its fallback",
    );
}

/// Every covered op gives the fallback's bits, for `F32` and `F64` alike.
///
/// The unary chain and the binary-and-clamp chain are each one region, so a dtype costs two
/// emitted modules and both paths' results are compared element by element at the bit level.
#[test]
#[ignore = "requires CUDA"]
fn a_covered_region_gives_the_per_op_bits() {
    let Some(mut engine) = engine() else { return };
    let len = 4096;

    let unary = [
        ElementwiseFusionOp::Exp,
        ElementwiseFusionOp::Log,
        ElementwiseFusionOp::Sin,
        ElementwiseFusionOp::Cos,
        ElementwiseFusionOp::Tanh,
        ElementwiseFusionOp::Sqrt,
        ElementwiseFusionOp::Rsqrt,
        ElementwiseFusionOp::Expm1,
        ElementwiseFusionOp::Log1p,
        ElementwiseFusionOp::Erf,
        ElementwiseFusionOp::Abs,
        ElementwiseFusionOp::Negate,
    ];
    // One region over one input: the values stay in each op's domain along the chain.
    let mut unary_ops = Vec::with_capacity(unary.len());
    for (position, &op) in unary.iter().enumerate() {
        let source = if position == 0 { 0 } else { 1 + position - 1 };
        unary_ops.push(inst(op, vec![source]));
    }
    let unary_plan =
        ElementwiseFusionPlan::new(DType::F64, 1, vec![1 + unary.len() - 1], unary_ops.clone());

    fn apply_unary(
        engine: &mut CudaEngine,
        op: ElementwiseFusionOp,
        input: TensorRead<'_>,
    ) -> Tensor {
        match op {
            ElementwiseFusionOp::Exp => engine.exp_read(input),
            ElementwiseFusionOp::Log => engine.log_read(input),
            ElementwiseFusionOp::Sin => engine.sin_read(input),
            ElementwiseFusionOp::Cos => engine.cos_read(input),
            ElementwiseFusionOp::Tanh => engine.tanh_read(input),
            ElementwiseFusionOp::Sqrt => engine.sqrt_read(input),
            ElementwiseFusionOp::Rsqrt => engine.rsqrt_read(input),
            ElementwiseFusionOp::Expm1 => engine.expm1_read(input),
            ElementwiseFusionOp::Log1p => engine.log1p_read(input),
            ElementwiseFusionOp::Erf => engine.erf_read(input),
            ElementwiseFusionOp::Abs => engine.abs_read(input),
            ElementwiseFusionOp::Negate => engine.neg_read(input),
            other => panic!("{other:?} is not a unary op"),
        }
        .expect("per-operation unary")
    }

    fn unary_reference(
        engine: &mut CudaEngine,
        input: &Tensor,
        ops: &[ElementwiseFusionOp],
    ) -> Tensor {
        let (first, rest) = ops.split_first().expect("the chain is not empty");
        let mut value = apply_unary(engine, *first, operand(input));
        for op in rest {
            value = apply_unary(engine, *op, operand(&value));
        }
        value
    }

    let inputs_f64 = ramp::<f64>(&engine, len, 0.1, 2.0);
    let fused = execute(&mut engine, &[&inputs_f64], &unary_plan)
        .expect("a covered unary region does not fail")
        .expect("the unary chain is in the covered vocabulary");
    let fallback = unary_reference(&mut engine, &inputs_f64, &unary);
    assert_same_bits::<f64>(&engine, &fused[0], &fallback, "the f64 unary chain");

    let inputs_f32 = ramp::<f32>(&engine, len, 0.1, 2.0);
    let unary_plan_f32 =
        ElementwiseFusionPlan::new(DType::F32, 1, vec![1 + unary.len() - 1], unary_ops);
    let fused = execute(&mut engine, &[&inputs_f32], &unary_plan_f32)
        .expect("a covered unary region does not fail")
        .expect("the unary chain is in the covered vocabulary");
    let fallback = unary_reference(&mut engine, &inputs_f32, &unary);
    assert_same_bits::<f32>(&engine, &fused[0], &fallback, "the f32 unary chain");

    // v4 = a * b; v5 = v4 + a; v6 = v5 - b; v7 = v6 / a; v8 = v7 ^ b;
    // v9 = max(v8, a); v10 = min(v9, b); v11 = clamp(v10, lower, upper)
    let binary_ops = vec![
        inst(ElementwiseFusionOp::Multiply, vec![0, 1]),
        inst(ElementwiseFusionOp::Add, vec![4, 0]),
        inst(ElementwiseFusionOp::Subtract, vec![5, 1]),
        inst(ElementwiseFusionOp::Divide, vec![6, 0]),
        inst(ElementwiseFusionOp::Pow, vec![7, 1]),
        inst(ElementwiseFusionOp::Maximum, vec![8, 0]),
        inst(ElementwiseFusionOp::Minimum, vec![9, 1]),
        inst(ElementwiseFusionOp::Clamp, vec![10, 2, 3]),
    ];

    fn binary_reference(
        engine: &mut CudaEngine,
        a: &Tensor,
        b: &Tensor,
        lower: &Tensor,
        upper: &Tensor,
    ) -> Tensor {
        let v4 = engine
            .mul_read(operand(a), operand(b))
            .expect("per-op multiply");
        let v5 = engine
            .add_read(operand(&v4), operand(a))
            .expect("per-op add");
        let v6 = engine
            .sub_read(operand(&v5), operand(b))
            .expect("per-op subtract");
        let v7 = engine
            .div_read(operand(&v6), operand(a))
            .expect("per-op divide");
        let v8 = engine
            .pow_read(operand(&v7), operand(b))
            .expect("per-op pow");
        let v9 = engine
            .maximum_read(operand(&v8), operand(a))
            .expect("per-op maximum");
        let v10 = engine
            .minimum_read(operand(&v9), operand(b))
            .expect("per-op minimum");
        engine
            .clamp_read(operand(&v10), operand(lower), operand(upper))
            .expect("per-op clamp")
    }

    for dtype in [DType::F64, DType::F32] {
        let plan = ElementwiseFusionPlan::new(dtype, 4, vec![11], binary_ops.clone());
        match dtype {
            DType::F64 => {
                let a = ramp::<f64>(&engine, len, 1.5, 2.5);
                let b = ramp::<f64>(&engine, len, 0.5, 1.5);
                let lower = ramp::<f64>(&engine, len, 0.1, 0.2);
                let upper = ramp::<f64>(&engine, len, 0.8, 0.9);
                let fused = execute(&mut engine, &[&a, &b, &lower, &upper], &plan)
                    .expect("a covered binary region does not fail")
                    .expect("the binary chain is in the covered vocabulary");
                let fallback = binary_reference(&mut engine, &a, &b, &lower, &upper);
                assert_same_bits::<f64>(&engine, &fused[0], &fallback, "the f64 binary chain");
            }
            _ => {
                let a = ramp::<f32>(&engine, len, 1.5, 2.5);
                let b = ramp::<f32>(&engine, len, 0.5, 1.5);
                let lower = ramp::<f32>(&engine, len, 0.1, 0.2);
                let upper = ramp::<f32>(&engine, len, 0.8, 0.9);
                let fused = execute(&mut engine, &[&a, &b, &lower, &upper], &plan)
                    .expect("a covered binary region does not fail")
                    .expect("the binary chain is in the covered vocabulary");
                let fallback = binary_reference(&mut engine, &a, &b, &lower, &upper);
                assert_same_bits::<f32>(&engine, &fused[0], &fallback, "the f32 binary chain");
            }
        }
    }
}

/// A region outside the vocabulary declines without launching and without failing.
///
/// The decline is what the runtime needs: `Ok(None)` sends the region down the per-instruction
/// path, which is the entry-by-entry code the region's ops already have.
#[test]
#[ignore = "requires CUDA"]
fn an_out_of_vocabulary_region_declines_without_an_error() {
    let Some(mut engine) = engine() else { return };
    let len = 64;
    let a = ramp::<f64>(&engine, len, 1.0, 2.0);
    let b = ramp::<f64>(&engine, len, 0.5, 1.5);

    // `remainder` has no fusion instruction.
    let remainder = ElementwiseFusionPlan::new(
        DType::F64,
        2,
        vec![2],
        vec![inst(ElementwiseFusionOp::Remainder, vec![0, 1])],
    );
    let before = launches(&engine);
    assert!(
        execute(&mut engine, &[&a, &b], &remainder)
            .expect("an unsupported region is a decline, not a failure")
            .is_none(),
        "a region with no instruction has to decline"
    );
    assert_eq!(
        launches(&engine),
        before,
        "a declined region launches nothing"
    );

    // The per-instruction path still serves it.
    let expected = engine
        .rem_read(operand(&a), operand(&b))
        .expect("the per-operation remainder entry serves the region");

    // A broadcast input view has no layout in the emitted entry.
    let broadcast = ElementwiseFusionPlan::with_input_views(
        DType::F64,
        vec![ElementwiseFusionInputView::broadcast_in_dim(
            vec![len],
            vec![0],
        )],
        vec![1],
        vec![inst(ElementwiseFusionOp::Negate, vec![0])],
    );
    assert!(
        execute(&mut engine, &[&a], &broadcast)
            .expect("a broadcast region is a decline, not a failure")
            .is_none(),
        "a broadcast input view has to decline"
    );

    // A region whose dtype is not real has no entry here.
    let complex = ElementwiseFusionPlan::new(
        DType::C64,
        1,
        vec![1],
        vec![inst(ElementwiseFusionOp::Negate, vec![0])],
    );
    assert!(
        execute(&mut engine, &[&a], &complex)
            .expect("a complex region is a decline, not a failure")
            .is_none(),
        "a complex region has to decline"
    );

    assert_eq!(read::<f64>(&engine, &expected).len(), len);
}

/// A prepared program's elementwise region runs as one launch.
///
/// This is the acceptance path end to end: the runtime plans the region at prepare time, the
/// executor hands it to the engine, and the engine's answer is one `cuLaunchKernel` for the three
/// instructions instead of three.
#[test]
#[ignore = "requires CUDA"]
fn a_prepared_program_runs_its_elementwise_region_in_one_launch() {
    use tenferro_runtime::{ExecutionEngine as _, GraphCompiler, Runtime, TraceContext};

    let Some(mut engine) = engine() else { return };
    let trace = TraceContext::new();
    let mut builder = Runtime::builder();
    builder
        .register_engine(crate::cuda::cuda_runtime_engine_registration(&engine).expect("register"))
        .expect("register engine");
    let runtime = builder.build().expect("build runtime");

    // y = tanh(x * x + x): three elementwise instructions, one region.
    let x = trace
        .input_symbolic_shape(DType::F64, 1)
        .expect("symbolic input");
    let squared = (&x * &x).expect("square");
    let shifted = (&squared + &x).expect("shift");
    let output = shifted.tanh().expect("tanh");
    let program = GraphCompiler::new()
        .compile(&[&output], &[&x])
        .expect("compile");

    let len = 4096;
    let values: Vec<f64> = (0..len).map(|index| index as f64 / len as f64).collect();
    let host = Tensor::from_typed(
        TypedTensor::<f64>::from_vec_col_major(vec![len], values.clone()).expect("host tensor"),
    );
    let input = upload_tensor(engine.runtime(), &host).expect("upload");
    let reads = [TensorRead::from_tensor(&input)];
    let prepared = runtime
        .prepare(&program, &reads, std::slice::from_ref(&engine.target()))
        .expect("prepare");
    // The first run compiles and binds; only the run after it is the one measured.
    runtime
        .warm_up(&mut [&mut engine], &prepared, &reads)
        .expect("warm up");

    let before = launches(&engine);
    let outputs = runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .expect("run the prepared program");
    let launched = launches(&engine) - before;
    assert_eq!(
        launched, 1,
        "a prepared region of three elementwise instructions has to be one launch"
    );
    assert_eq!(outputs.len(), 1);

    let value = outputs
        .into_iter()
        .next()
        .expect("one output")
        .into_tensor(&mut engine)
        .expect("materialize the output");
    let got: Vec<f64> = read(&engine, &value);
    let want: Vec<f64> = values
        .iter()
        .map(|value| (value * value + value).tanh())
        .collect();
    for (index, (got, want)) in got.iter().zip(&want).enumerate() {
        assert!(
            (got - want).abs() <= 1e-12,
            "element {index}: the prepared run gave {got}, the definition {want}"
        );
    }
}
