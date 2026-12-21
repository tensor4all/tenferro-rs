//! The elementwise region path: its translation, its launch count and its bit identity.
//!
//! The translation tests run anywhere (they never touch a device). The launch and bit-identity
//! tests need a CUDA device, so they are ignored by default: run them with
//! `cargo test -p tenferro-gpu --features cuda --lib elementwise_region -- --ignored`.

use std::collections::HashSet;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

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
    engine
        .runtime()
        .stats()
        .expect("runtime stats")
        .retirement
        .launches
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

/// A real payload the tests can build an input of, with the host arithmetic a mirror of a
/// chain needs (Rust never contracts `a * b + c`, so the host's two roundings are the
/// per-operation launches').
trait Sample:
    Bits
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn sample(value: f64) -> Self;
    /// The smallest positive subnormal.
    fn subnormal() -> Self;
    /// `self * by + add` with one rounding, as a contracted FMA computes it.
    fn mul_add_once(self, by: Self, add: Self) -> Self;
    fn host_abs(self) -> Self;
    fn host_pow(self, exponent: Self) -> Self;
    fn host_is_nan(self) -> bool;
}

impl Sample for f32 {
    fn sample(value: f64) -> Self {
        value as f32
    }
    fn subnormal() -> Self {
        f32::from_bits(1)
    }
    fn mul_add_once(self, by: Self, add: Self) -> Self {
        self.mul_add(by, add)
    }
    fn host_abs(self) -> Self {
        self.abs()
    }
    fn host_pow(self, exponent: Self) -> Self {
        self.powf(exponent)
    }
    fn host_is_nan(self) -> bool {
        self.is_nan()
    }
}

impl Sample for f64 {
    fn sample(value: f64) -> Self {
        value
    }
    fn subnormal() -> Self {
        f64::from_bits(1)
    }
    fn mul_add_once(self, by: Self, add: Self) -> Self {
        self.mul_add(by, add)
    }
    fn host_abs(self) -> Self {
        self.abs()
    }
    fn host_pow(self, exponent: Self) -> Self {
        self.powf(exponent)
    }
    fn host_is_nan(self) -> bool {
        self.is_nan()
    }
}

/// A deterministic pseudo-random value in `[low, high)` for element `index` of stream `seed`
/// (SplitMix64), so every element carries a full-width mantissa and its products round.
fn uniform(seed: u64, index: usize, low: f64, high: f64) -> f64 {
    let mut z = seed.wrapping_add((index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let unit = (z >> 11) as f64 / (1u64 << 53) as f64;
    low + (high - low) * unit
}

/// `len` host values: `specials` first, then `draw(index)` for the rest.
fn values<T: Sample>(len: usize, specials: &[T], draw: impl Fn(usize) -> f64) -> Vec<T> {
    (0..len)
        .map(|index| {
            specials
                .get(index)
                .copied()
                .unwrap_or_else(|| T::sample(draw(index)))
        })
        .collect()
}

/// `+0`, `-0` and the two smallest subnormals: the special values a chain operand starts with.
fn zeros_and_subnormals<T: Sample>() -> [T; 4] {
    [
        T::sample(0.0),
        T::sample(-0.0),
        T::subnormal(),
        -T::subnormal(),
    ]
}

/// A divisor: magnitude in `[0.5, 2)` with a pseudo-random sign, after `±1` and `±subnormal`
/// (a subnormal divisor sends the chain to `±inf`, which the clamp then bounds).
fn divisor<T: Sample>(len: usize, seed: u64) -> Vec<T> {
    let specials = [
        T::sample(1.0),
        T::sample(-1.0),
        T::subnormal(),
        -T::subnormal(),
    ];
    values(len, &specials, |index| {
        let magnitude = uniform(seed, index, 0.5, 2.0);
        if uniform(seed + 1, index, 0.0, 1.0) < 0.5 {
            magnitude
        } else {
            -magnitude
        }
    })
}

/// How a two-way select (`Maximum`, `Minimum`) resolved, read off the per-operation
/// intermediates: `true` where it returned its chain operand and not the other one.
///
/// Asserts the other operand won somewhere too, so the select itself is exercised.
fn select_passes<T: Bits>(out: &[T], chain: &[T], other: &[T], what: &str) -> Vec<bool> {
    let mut others = 0usize;
    let passes = out
        .iter()
        .zip(chain)
        .zip(other)
        .map(|((&out, &chain), &other)| {
            let (out, chain, other) = (out.bits(), chain.bits(), other.bits());
            if out == other && out != chain {
                others += 1;
            }
            out == chain && out != other
        })
        .collect();
    assert!(
        others > 0,
        "{what}: never returned its other operand, so the select is not exercised"
    );
    passes
}

/// How a clamp resolved: `true` where it returned its value strictly inside the bounds.
///
/// Asserts both bounds were hit somewhere, so the clamp is exercised on both sides.
fn clamp_passes<T: Bits>(
    out: &[T],
    value: &[T],
    lower: &[T],
    upper: &[T],
    what: &str,
) -> Vec<bool> {
    let (mut lows, mut highs) = (0usize, 0usize);
    let passes = (0..out.len())
        .map(|index| {
            let (out, value) = (out[index].bits(), value[index].bits());
            let (lower, upper) = (lower[index].bits(), upper[index].bits());
            if out == lower && out != value {
                lows += 1;
            }
            if out == upper && out != value {
                highs += 1;
            }
            out == value && out != lower && out != upper
        })
        .collect();
    assert!(lows > 0, "{what}: the lower bound was never hit");
    assert!(highs > 0, "{what}: the upper bound was never hit");
    passes
}

/// Assert at least one element in eight passes every select of the chain through to the
/// output: on those elements every upstream op's bits are the compared bits.
fn assert_chain_reaches_output(passes: &[bool], what: &str) -> usize {
    let reached = passes.iter().filter(|&&pass| pass).count();
    assert!(
        reached * 8 >= passes.len(),
        "{what}: only {reached} of {} elements carry the chain to the output; the selects mask \
         the upstream ops everywhere else",
        passes.len()
    );
    reached
}

/// Assert an op's output is not saturated: at least a quarter of its elements are distinct.
fn assert_varies<T: Bits>(values: &[T], what: &str) {
    let distinct: HashSet<u64> = values.iter().map(|value| value.bits()).collect();
    assert!(
        distinct.len() * 4 >= values.len(),
        "{what}: only {} distinct values over {} elements, so the op is (nearly) constant and \
         its bits are not compared",
        distinct.len(),
        values.len()
    );
}

/// Assert no compared value is NaN: a NaN's sign and payload are not part of the contract, and
/// a NaN chain would compare nothing.
fn assert_no_nan<T: Sample>(values: &[T], what: &str) {
    assert!(
        values.iter().all(|value| !value.host_is_nan()),
        "{what}: the chain produced a NaN"
    );
}

/// Assert a contracted `a * b + a` would change a compared output: on some element that reaches
/// the output, the host mirror of the rest of the chain (`rest`) differs between the two-rounding
/// and the one-rounding (FMA) value. This is what makes the bit comparison sensitive to the
/// `--fmad=false` the fused compile passes.
fn assert_contraction_is_visible<T: Sample>(
    a: &[T],
    b: &[T],
    reached: &[bool],
    rest: impl Fn(usize, T) -> T,
    what: &str,
) {
    let visible = (0..a.len())
        .filter(|&index| reached[index])
        .filter(|&index| {
            let separate = a[index] * b[index] + a[index];
            let contracted = a[index].mul_add_once(b[index], a[index]);
            rest(index, separate).bits() != rest(index, contracted).bits()
        })
        .count();
    assert!(
        visible > 0,
        "{what}: no compared element distinguishes a contracted `a * b + a` from two roundings"
    );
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

/// A `BroadcastInDim` input view, a non-topological operand, a wrong operand count, and an
/// over-long region decline.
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

    // One operand too many and one too few for the op's instruction.
    let too_many = ElementwiseFusionPlan::new(
        DType::F64,
        1,
        vec![1],
        vec![inst(ElementwiseFusionOp::Negate, vec![0, 0])],
    );
    assert!(
        fusion_plan(&too_many).is_none(),
        "an op with more operands than its instruction takes has to decline, not error"
    );
    let too_few = ElementwiseFusionPlan::new(
        DType::F64,
        2,
        vec![2],
        vec![inst(ElementwiseFusionOp::Add, vec![0])],
    );
    assert!(
        fusion_plan(&too_few).is_none(),
        "an op with fewer operands than its instruction takes has to decline, not error"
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
///
/// The inputs are mixed-sign pseudo-random values after `±0`, `±1` and subnormals, so the clamp
/// passes most elements through and hits both bounds on others: every one of the six
/// instructions reaches the compared bits, which the test asserts from the per-operation
/// intermediates rather than assumes.
#[test]
#[ignore = "requires CUDA"]
fn a_covered_region_is_one_launch() {
    let Some(mut engine) = engine() else { return };
    let len = 4096;
    let a_host: Vec<f64> = divisor(len, 1);
    let b_host: Vec<f64> = values(len, &zeros_and_subnormals(), |index| {
        uniform(3, index, -2.0, 2.0)
    });
    let lower_host: Vec<f64> = values(len, &[], |index| uniform(4, index, -3.0, -1.0));
    let upper_host: Vec<f64> = values(len, &[], |index| uniform(5, index, 0.0, 2.0));
    let a = device(&engine, vec![len], a_host.clone());
    let b = device(&engine, vec![len], b_host.clone());
    let lower = device(&engine, vec![len], lower_host.clone());
    let upper = device(&engine, vec![len], upper_host.clone());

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

    // Every instruction reaches the compared bits.
    let fallback_values: Vec<f64> = read(&engine, &fallback);
    let v8_values: Vec<f64> = read(&engine, &v8);
    assert_no_nan(&fallback_values, "the per-operation chain");
    for (tensor, what) in [
        (&v4, "multiply"),
        (&v5, "add"),
        (&v6, "subtract"),
        (&v7, "divide"),
        (&v8, "negate"),
    ] {
        assert_varies::<f64>(&read(&engine, tensor), what);
    }
    let reached = clamp_passes(
        &fallback_values,
        &v8_values,
        &lower_host,
        &upper_host,
        "clamp",
    );
    assert_chain_reaches_output(&reached, "the six-instruction chain");
    assert_contraction_is_visible(
        &a_host,
        &b_host,
        &reached,
        |index, v5| -((v5 - b_host[index]) / a_host[index]),
        "the six-instruction chain",
    );

    assert_same_bits::<f64>(
        &engine,
        &outputs[0],
        &fallback,
        "the region and its fallback",
    );
}

/// The unary chain: `Abs` sees negative values, and no op saturates.
const UNARY_CHAIN: [ElementwiseFusionOp; 12] = [
    ElementwiseFusionOp::Sin,
    ElementwiseFusionOp::Abs,
    ElementwiseFusionOp::Negate,
    ElementwiseFusionOp::Erf,
    ElementwiseFusionOp::Exp,
    ElementwiseFusionOp::Rsqrt,
    ElementwiseFusionOp::Log,
    ElementwiseFusionOp::Sqrt,
    ElementwiseFusionOp::Expm1,
    ElementwiseFusionOp::Log1p,
    ElementwiseFusionOp::Tanh,
    ElementwiseFusionOp::Cos,
];

fn apply_unary(engine: &mut CudaEngine, op: ElementwiseFusionOp, input: TensorRead<'_>) -> Tensor {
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

/// The unary chain on `T`: fused once, then op by op, compared bit for bit, with every op's
/// output asserted unsaturated and `Abs`'s input asserted to hold negatives.
fn unary_chain_gives_the_per_op_bits<T: Sample>(engine: &mut CudaEngine, dtype: DType, len: usize) {
    let input: Vec<T> = values(len, &zeros_and_subnormals(), |index| {
        uniform(7, index, -3.0, 3.0)
    });
    let input = device(engine, vec![len], input);
    let ops = UNARY_CHAIN
        .iter()
        .enumerate()
        .map(|(position, &op)| inst(op, vec![position]))
        .collect();
    let plan = ElementwiseFusionPlan::new(dtype, 1, vec![UNARY_CHAIN.len()], ops);
    let fused = execute(engine, &[&input], &plan)
        .expect("a covered unary region does not fail")
        .expect("the unary chain is in the covered vocabulary");

    let mut intermediates: Vec<Tensor> = Vec::with_capacity(UNARY_CHAIN.len());
    for op in UNARY_CHAIN {
        let value = apply_unary(engine, op, operand(intermediates.last().unwrap_or(&input)));
        intermediates.push(value);
    }
    for (op, value) in UNARY_CHAIN.iter().zip(&intermediates) {
        let values: Vec<T> = read(engine, value);
        assert_no_nan(&values, &format!("{dtype:?} {op:?}"));
        assert_varies(&values, &format!("{dtype:?} {op:?}"));
    }
    let abs_input: Vec<T> = read(engine, &intermediates[0]);
    let negatives = abs_input
        .iter()
        .filter(|&&value| value < T::sample(0.0))
        .count();
    assert!(
        negatives * 4 >= len,
        "{dtype:?}: `Abs` has to see negative inputs, saw {negatives} of {len}"
    );
    let fallback = intermediates.last().expect("the chain is not empty");
    assert_same_bits::<T>(
        engine,
        &fused[0],
        fallback,
        &format!("the {dtype:?} unary chain"),
    );
}

/// The binary chain on `T` over inputs `a, b, c, lower, upper`:
///
/// `v5 = a * b; v6 = v5 + a; v7 = v6 - b; v8 = v7 / a; v9 = |v8|; v10 = v9 ^ b;
/// v11 = max(v10, a); v12 = min(v11, c); v13 = clamp(v12, lower, upper)`.
///
/// `v8` takes both signs, so `Abs` matters and `Pow` sees a non-negative base; each select
/// returns its other operand on some elements and the chain on at least one in eight, which the
/// test asserts from the per-operation intermediates, so every op reaches the compared bits.
fn binary_chain_gives_the_per_op_bits<T: Sample>(
    engine: &mut CudaEngine,
    dtype: DType,
    len: usize,
) {
    let a_host: Vec<T> = divisor(len, 1);
    let b_host: Vec<T> = values(len, &zeros_and_subnormals(), |index| {
        uniform(3, index, -2.0, 2.0)
    });
    let c_host: Vec<T> = values(len, &[], |index| uniform(6, index, 0.0, 4.0));
    let lower_host: Vec<T> = values(len, &[], |index| uniform(8, index, -0.5, 0.5));
    let upper_host: Vec<T> = values(len, &[], |index| uniform(9, index, 0.5, 3.0));
    let a = device(engine, vec![len], a_host.clone());
    let b = device(engine, vec![len], b_host.clone());
    let c = device(engine, vec![len], c_host.clone());
    let lower = device(engine, vec![len], lower_host.clone());
    let upper = device(engine, vec![len], upper_host.clone());

    let plan = ElementwiseFusionPlan::new(
        dtype,
        5,
        vec![13],
        vec![
            inst(ElementwiseFusionOp::Multiply, vec![0, 1]),
            inst(ElementwiseFusionOp::Add, vec![5, 0]),
            inst(ElementwiseFusionOp::Subtract, vec![6, 1]),
            inst(ElementwiseFusionOp::Divide, vec![7, 0]),
            inst(ElementwiseFusionOp::Abs, vec![8]),
            inst(ElementwiseFusionOp::Pow, vec![9, 1]),
            inst(ElementwiseFusionOp::Maximum, vec![10, 0]),
            inst(ElementwiseFusionOp::Minimum, vec![11, 2]),
            inst(ElementwiseFusionOp::Clamp, vec![12, 3, 4]),
        ],
    );
    let fused = execute(engine, &[&a, &b, &c, &lower, &upper], &plan)
        .expect("a covered binary region does not fail")
        .expect("the binary chain is in the covered vocabulary");

    let v5 = engine
        .mul_read(operand(&a), operand(&b))
        .expect("per-op multiply");
    let v6 = engine
        .add_read(operand(&v5), operand(&a))
        .expect("per-op add");
    let v7 = engine
        .sub_read(operand(&v6), operand(&b))
        .expect("per-op subtract");
    let v8 = engine
        .div_read(operand(&v7), operand(&a))
        .expect("per-op divide");
    let v9 = engine.abs_read(operand(&v8)).expect("per-op abs");
    let v10 = engine
        .pow_read(operand(&v9), operand(&b))
        .expect("per-op pow");
    let v11 = engine
        .maximum_read(operand(&v10), operand(&a))
        .expect("per-op maximum");
    let v12 = engine
        .minimum_read(operand(&v11), operand(&c))
        .expect("per-op minimum");
    let fallback = engine
        .clamp_read(operand(&v12), operand(&lower), operand(&upper))
        .expect("per-op clamp");

    let what = format!("the {dtype:?} binary chain");
    for (tensor, op) in [
        (&v5, "multiply"),
        (&v6, "add"),
        (&v7, "subtract"),
        (&v8, "divide"),
        (&v9, "abs"),
        (&v10, "pow"),
    ] {
        let values: Vec<T> = read(engine, tensor);
        assert_no_nan(&values, &format!("{what}: {op}"));
        assert_varies(&values, &format!("{what}: {op}"));
    }
    let v8_values: Vec<T> = read(engine, &v8);
    let negatives = v8_values
        .iter()
        .filter(|&&value| value < T::sample(0.0))
        .count();
    assert!(
        negatives * 8 >= len,
        "{what}: `Abs` has to see negative inputs, saw {negatives} of {len}"
    );
    let v10_values: Vec<T> = read(engine, &v10);
    let v11_values: Vec<T> = read(engine, &v11);
    let v12_values: Vec<T> = read(engine, &v12);
    let fallback_values: Vec<T> = read(engine, &fallback);
    assert_no_nan(&fallback_values, &what);
    let maximum = select_passes(&v11_values, &v10_values, &a_host, "maximum");
    let minimum = select_passes(&v12_values, &v11_values, &c_host, "minimum");
    let clamp = clamp_passes(
        &fallback_values,
        &v12_values,
        &lower_host,
        &upper_host,
        "clamp",
    );
    let reached: Vec<bool> = (0..len)
        .map(|index| maximum[index] && minimum[index] && clamp[index])
        .collect();
    assert_chain_reaches_output(&reached, &what);
    assert_contraction_is_visible(
        &a_host,
        &b_host,
        &reached,
        |index, v6| {
            ((v6 - b_host[index]) / a_host[index])
                .host_abs()
                .host_pow(b_host[index])
        },
        &what,
    );

    assert_same_bits::<T>(engine, &fused[0], &fallback, &what);
}

/// Every covered op gives the fallback's bits, for `F32` and `F64` alike.
///
/// The unary chain and the binary-and-clamp chain are each one region, so a dtype costs two
/// emitted modules and both paths' results are compared element by element at the bit level.
/// The inputs are chosen, and asserted, so that no op is masked out of the comparison: every
/// select passes the chain through on at least one element in eight, no op is constant, `Abs`
/// sees negative values, and a contracted `a * b + a` would change a compared element.
#[test]
#[ignore = "requires CUDA"]
fn a_covered_region_gives_the_per_op_bits() {
    let Some(mut engine) = engine() else { return };
    let len = 4096;
    unary_chain_gives_the_per_op_bits::<f64>(&mut engine, DType::F64, len);
    unary_chain_gives_the_per_op_bits::<f32>(&mut engine, DType::F32, len);
    binary_chain_gives_the_per_op_bits::<f64>(&mut engine, DType::F64, len);
    binary_chain_gives_the_per_op_bits::<f32>(&mut engine, DType::F32, len);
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

// ---------------------------------------------------------------------------------------------
// Activations spliced into a region (#3138 Step 2)
// ---------------------------------------------------------------------------------------------

const ACTIVATIONS: [(ElementwiseFusionOp, tenferro_tensor::ActivationOp); 5] = [
    (
        ElementwiseFusionOp::Sigmoid,
        tenferro_tensor::ActivationOp::Sigmoid,
    ),
    (
        ElementwiseFusionOp::Silu,
        tenferro_tensor::ActivationOp::Silu,
    ),
    (
        ElementwiseFusionOp::Softplus,
        tenferro_tensor::ActivationOp::Softplus,
    ),
    (
        ElementwiseFusionOp::Gelu,
        tenferro_tensor::ActivationOp::Gelu,
    ),
    (
        ElementwiseFusionOp::GeluTanh,
        tenferro_tensor::ActivationOp::GeluTanh,
    ),
];

/// `v2 = a * b; v3 = act(v2); v4 = v3 + a`: an activation between a producer and a consumer.
fn producer_activation_consumer(dtype: DType, op: ElementwiseFusionOp) -> ElementwiseFusionPlan {
    ElementwiseFusionPlan::new(
        dtype,
        2,
        vec![4],
        vec![
            inst(ElementwiseFusionOp::Multiply, vec![0, 1]),
            inst(op, vec![2]),
            inst(ElementwiseFusionOp::Add, vec![3, 0]),
        ],
    )
}

/// The region carries the standalone kernel's own rows, renumbered after the producer, and its
/// only live-out is the consumer: the fragment's mask is read inside the fragment alone.
#[test]
fn an_activation_is_spliced_as_the_standalone_fragment() {
    use t4a_cuda_kernels::fusion::{FusionOp, FusionOperand};

    use crate::cuda::structural::activation::{activation_fragment, activation_plan};

    for dtype in [DType::F32, DType::F64] {
        for (fusion_op, activation) in ACTIVATIONS {
            let plan = producer_activation_consumer(dtype, fusion_op);
            let fusion = fusion_plan(&plan)
                .unwrap_or_else(|| panic!("{activation:?} on {dtype:?} splices into the region"));
            let (fragment, result) = activation_fragment(activation, FusionOperand::Value(0), 1);
            let n = fragment.len();
            assert_eq!(fusion.instructions.len(), n + 2, "{activation:?}");
            assert_eq!(fusion.instructions[0].op, FusionOp::Mul);
            assert_eq!(
                &fusion.instructions[1..=n],
                fragment.as_slice(),
                "{activation:?}: the spliced rows are the fragment's"
            );
            assert_eq!(result, FusionOperand::Value(n as u32));
            assert_eq!(fusion.instructions[n + 1].op, FusionOp::Add);
            assert_eq!(
                fusion.instructions[n + 1].operands,
                vec![result, FusionOperand::Input(0)],
                "{activation:?}: the consumer reads the fragment's result"
            );
            assert_eq!(fusion.outputs, vec![FusionOperand::Value(n as u32 + 1)]);
            // Outside the fragment nothing names a fragment value but its result.
            let inside = 1..=n as u32;
            for operand in fusion.instructions[n + 1]
                .operands
                .iter()
                .chain(&fusion.outputs)
            {
                if let FusionOperand::Value(k) = operand {
                    assert!(
                        !inside.contains(k) || *operand == result,
                        "{activation:?}: value {k} leaks out of the fragment"
                    );
                }
            }
            // The standalone kernel is the same constructor over `Input(0)` from zero.
            let standalone = activation_plan(activation, t4a_cuda_kernels::DType::F64);
            let (rows, last) = activation_fragment(activation, FusionOperand::Input(0), 0);
            assert_eq!(standalone.instructions, rows, "{activation:?}");
            assert_eq!(standalone.outputs, vec![last], "{activation:?}");
            let emitted = t4a_cuda_kernels::fusion::emit_fusion(&fusion)
                .unwrap_or_else(|error| panic!("{activation:?} on {dtype:?}: {error}"));
            let manifest = emitted.manifest();
            assert_eq!(
                (manifest.inputs, manifest.outputs),
                (2, 1),
                "{activation:?}"
            );
        }
    }
}

/// Two activations in one region each get their own, non-overlapping fragment.
#[test]
fn chained_activations_number_their_fragments_apart() {
    use t4a_cuda_kernels::fusion::FusionOperand;

    use crate::cuda::structural::activation::activation_fragment;

    let plan = ElementwiseFusionPlan::new(
        DType::F64,
        1,
        vec![2],
        vec![
            inst(ElementwiseFusionOp::Gelu, vec![0]),
            inst(ElementwiseFusionOp::Sigmoid, vec![1]),
        ],
    );
    let fusion = fusion_plan(&plan).expect("two activations splice");
    let (gelu, gelu_out) = activation_fragment(
        tenferro_tensor::ActivationOp::Gelu,
        FusionOperand::Input(0),
        0,
    );
    let (sigmoid, sigmoid_out) = activation_fragment(
        tenferro_tensor::ActivationOp::Sigmoid,
        gelu_out,
        gelu.len() as u32,
    );
    let expected: Vec<_> = gelu.into_iter().chain(sigmoid).collect();
    assert_eq!(fusion.instructions, expected);
    assert_eq!(fusion.outputs, vec![sigmoid_out]);
}

/// On a device, `a * b -> act -> + a` is one launch, and its bits are the per-operation chain's
/// with the activation run by its standalone kernel (`activation_read`), for every activation
/// and both real dtypes.
fn activation_region_gives_the_standalone_bits<T: Sample>(
    engine: &mut CudaEngine,
    dtype: DType,
    len: usize,
) {
    let a_host: Vec<T> = values(len, &[], |index| uniform(11, index, -3.0, 3.0));
    let b_host: Vec<T> = values(len, &zeros_and_subnormals(), |index| {
        uniform(12, index, -2.5, 2.5)
    });
    let a = device(engine, vec![len], a_host);
    let b = device(engine, vec![len], b_host);
    for (fusion_op, activation) in ACTIVATIONS {
        let plan = producer_activation_consumer(dtype, fusion_op);
        // Prepare (compile) once outside the counted launch.
        execute(engine, &[&a, &b], &plan)
            .expect("a spliced region does not fail")
            .expect("the spliced region is covered");
        let before = launches(engine);
        let fused = execute(engine, &[&a, &b], &plan)
            .expect("a spliced region does not fail")
            .expect("the spliced region is covered");
        assert_eq!(
            launches(engine) - before,
            1,
            "{activation:?} on {dtype:?}: producer, activation and consumer are one launch"
        );
        let product = engine
            .mul_read(operand(&a), operand(&b))
            .expect("per-op multiply");
        let activated = engine
            .activation_read(activation, operand(&product))
            .expect("standalone activation kernel");
        let fallback = engine
            .add_read(operand(&activated), operand(&a))
            .expect("per-op add");
        let what = format!("{activation:?} on {dtype:?}");
        assert_varies::<T>(&read(engine, &activated), &what);
        assert_same_bits::<T>(engine, &fused[0], &fallback, &what);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn an_activation_inside_a_region_is_one_launch_with_the_standalone_bits() {
    let Some(mut engine) = engine() else { return };
    let len = 4096;
    activation_region_gives_the_standalone_bits::<f64>(&mut engine, DType::F64, len);
    activation_region_gives_the_standalone_bits::<f32>(&mut engine, DType::F32, len);
}
