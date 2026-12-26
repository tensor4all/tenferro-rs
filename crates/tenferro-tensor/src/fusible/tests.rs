use std::hash::{DefaultHasher, Hash, Hasher};

use super::*;
use crate::{ErrorKind, ValidationKind};

const INVALID: ErrorKind = ErrorKind::Validation(ValidationKind::InvalidArgument);

/// The public spelling of every private op. The match is exhaustive, so a new
/// private op does not compile until it has a public one.
fn public_of(op: ElementwiseFusionOp) -> FusibleOp {
    use ElementwiseFusionOp as P;
    match op {
        P::Add => FusibleOp::Add,
        P::Subtract => FusibleOp::Subtract,
        P::Multiply => FusibleOp::Multiply,
        P::Negate => FusibleOp::Negate,
        P::Conj => FusibleOp::Conj,
        P::Divide => FusibleOp::Divide,
        P::Remainder => FusibleOp::Remainder,
        P::Abs => FusibleOp::Abs,
        P::Maximum => FusibleOp::Maximum,
        P::Minimum => FusibleOp::Minimum,
        P::Clamp => FusibleOp::Clamp,
        P::Exp => FusibleOp::Exp,
        P::Log => FusibleOp::Log,
        P::Sin => FusibleOp::Sin,
        P::Cos => FusibleOp::Cos,
        P::Tanh => FusibleOp::Tanh,
        P::Sqrt => FusibleOp::Sqrt,
        P::Rsqrt => FusibleOp::Rsqrt,
        P::Pow => FusibleOp::Pow,
        P::Expm1 => FusibleOp::Expm1,
        P::Log1p => FusibleOp::Log1p,
        P::Erf => FusibleOp::Erf,
        P::Erfc => FusibleOp::Erfc,
        P::Xlogy => FusibleOp::Xlogy,
        P::Sigmoid => FusibleOp::Sigmoid,
        P::Silu => FusibleOp::Silu,
        P::Softplus => FusibleOp::Softplus,
        P::Gelu => FusibleOp::Gelu,
        P::GeluTanh => FusibleOp::GeluTanh,
    }
}

fn arity_of(op: ElementwiseFusionOp) -> usize {
    use ElementwiseFusionOp as P;
    match op {
        P::Clamp => 3,
        P::Add
        | P::Subtract
        | P::Multiply
        | P::Divide
        | P::Remainder
        | P::Maximum
        | P::Minimum
        | P::Pow
        | P::Xlogy => 2,
        _ => 1,
    }
}

fn inputs(builder: &mut FusibleBodyBuilder, count: usize) -> Vec<FusibleValue> {
    (0..count)
        .map(|index| builder.input(index).unwrap())
        .collect()
}

#[test]
fn public_and_private_operations_stay_in_step() {
    let mut seen = Vec::new();
    for private in ElementwiseFusionOp::iter() {
        let public = public_of(private);
        assert_eq!(public.lower(), (private, arity_of(private)), "{public:?}");
        assert!(!seen.contains(&public), "{public:?}");
        seen.push(public);
    }
    assert_eq!(seen.len(), 29);
}

#[test]
fn every_operation_builds_the_directly_constructed_plan() {
    for private in ElementwiseFusionOp::iter() {
        let arity = arity_of(private);
        let mut builder = FusibleBody::builder(DType::F64, arity);
        let operands = inputs(&mut builder, arity);
        let value = builder.apply(public_of(private), &operands).unwrap();
        let body = builder.finish(&[value]).unwrap();
        assert_eq!((body.input_count(), body.output_count()), (arity, 1));
        let direct = ElementwiseFusionPlan::new(
            DType::F64,
            arity,
            vec![arity],
            vec![ElementwiseFusionInst::new(private, (0..arity).collect())],
        );
        assert_eq!(ElementwiseFusionPlan::from(body), direct, "{private:?}");
    }
}

fn two_outputs() -> FusibleBody {
    let mut builder = FusibleBody::builder(DType::F32, 2);
    let x = builder.input(0).unwrap();
    let y = builder.input(1).unwrap();
    let sum = builder.apply(FusibleOp::Add, &[x, y]).unwrap();
    let tanh = builder.apply(FusibleOp::Tanh, &[sum]).unwrap();
    let product = builder.apply(FusibleOp::Multiply, &[tanh, x]).unwrap();
    builder.finish(&[product, sum, y]).unwrap()
}

#[test]
fn multi_operation_multi_output_body_builds_the_plan() {
    let body = two_outputs();
    assert_eq!(body.dtype(), DType::F32);
    assert_eq!((body.input_count(), body.output_count()), (2, 3));
    let direct = ElementwiseFusionPlan::new(
        DType::F32,
        2,
        vec![4, 2, 1],
        vec![
            ElementwiseFusionInst::new(ElementwiseFusionOp::Add, vec![0, 1]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Tanh, vec![2]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Multiply, vec![3, 0]),
        ],
    );
    assert_eq!(ElementwiseFusionPlan::from(body), direct);
}

/// The builder identity is not part of a body.
#[test]
fn equal_bodies_from_two_builders_compare_and_hash_equal() {
    let hash = |body: &FusibleBody| {
        let mut hasher = DefaultHasher::new();
        body.hash(&mut hasher);
        hasher.finish()
    };
    let (first, second) = (two_outputs(), two_outputs());
    assert_eq!(first, second);
    assert_eq!(hash(&first), hash(&second));
}

#[test]
fn input_index_out_of_range_is_rejected() {
    let mut builder = FusibleBody::builder(DType::F64, 1);
    assert_eq!(builder.input(1).unwrap_err().kind(), INVALID);
}

#[test]
fn wrong_operand_count_is_rejected_for_every_operation() {
    for private in ElementwiseFusionOp::iter() {
        let arity = arity_of(private);
        let mut builder = FusibleBody::builder(DType::F64, 1);
        let x = builder.input(0).unwrap();
        for count in [arity - 1, arity + 1] {
            let error = builder
                .apply(public_of(private), &vec![x; count])
                .unwrap_err();
            assert_eq!(error.kind(), INVALID, "{private:?} with {count}");
        }
    }
}

/// A value of another builder is refused even when its index is in range.
#[test]
fn foreign_values_are_rejected_by_apply_and_finish() {
    let mut first = FusibleBody::builder(DType::F64, 2);
    let mut second = FusibleBody::builder(DType::F64, 2);
    let own = first.input(0).unwrap();
    let foreign = second.input(0).unwrap();
    assert_ne!(own, foreign);
    for operands in [[foreign, own], [own, foreign]] {
        let error = first.apply(FusibleOp::Add, &operands).unwrap_err();
        assert_eq!(error.kind(), INVALID);
    }
    let value = first.apply(FusibleOp::Negate, &[own]).unwrap();
    let error = first.finish(&[value, foreign]).unwrap_err();
    assert_eq!(error.kind(), INVALID);
}

/// A rejected call adds no instruction.
#[test]
fn a_rejected_operation_leaves_the_builder_unchanged() {
    let mut builder = FusibleBody::builder(DType::F64, 1);
    let x = builder.input(0).unwrap();
    assert!(builder.apply(FusibleOp::Add, &[x]).is_err());
    let y = builder.apply(FusibleOp::Exp, &[x]).unwrap();
    let body = builder.finish(&[y]).unwrap();
    assert_eq!(ElementwiseFusionPlan::from(body).ops().len(), 1);
}

#[test]
fn abs_is_rejected_for_complex_dtypes_only() {
    for dtype in [DType::C32, DType::C64] {
        let mut builder = FusibleBody::builder(dtype, 1);
        let x = builder.input(0).unwrap();
        let error = builder.apply(FusibleOp::Abs, &[x]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(builder.apply(FusibleOp::Conj, &[x]).is_ok());
    }
    for dtype in [DType::F32, DType::F64, DType::I32, DType::I64] {
        let mut builder = FusibleBody::builder(dtype, 1);
        let x = builder.input(0).unwrap();
        assert!(builder.apply(FusibleOp::Abs, &[x]).is_ok(), "{dtype:?}");
    }
}

#[test]
fn finish_rejects_a_body_without_inputs_or_outputs() {
    let error = FusibleBody::builder(DType::F64, 0).finish(&[]).unwrap_err();
    assert_eq!(error.kind(), INVALID);
    assert!(error.to_string().contains("input"), "{error}");
    let error = FusibleBody::builder(DType::F64, 1).finish(&[]).unwrap_err();
    assert_eq!(error.kind(), INVALID);
    assert!(error.to_string().contains("output"), "{error}");
}

/// The documented input-count limit.
const LIMIT: usize = u16::MAX as usize;

#[test]
fn input_count_above_the_limit_is_a_typed_error() {
    for count in [LIMIT + 1, usize::MAX] {
        let mut builder = FusibleBody::builder(DType::F64, count);
        let error = builder.input(0).unwrap_err();
        assert_eq!(error.kind(), INVALID, "{count}");
        assert!(error.to_string().contains("input_count"), "{error}");
        let error = builder.finish(&[]).unwrap_err();
        assert_eq!(error.kind(), INVALID, "{count}");
        assert!(error.to_string().contains("input_count"), "{error}");
    }
}

#[test]
fn input_count_at_the_limit_builds_a_body() {
    let mut builder = FusibleBody::builder(DType::F64, LIMIT);
    let first = builder.input(0).unwrap();
    let last = builder.input(LIMIT - 1).unwrap();
    let sum = builder.apply(FusibleOp::Add, &[first, last]).unwrap();
    let body = builder.finish(&[sum]).unwrap();
    assert_eq!((body.input_count(), body.output_count()), (LIMIT, 1));
}
