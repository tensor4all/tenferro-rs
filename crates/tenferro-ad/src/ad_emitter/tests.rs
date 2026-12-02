//! Rule bodies against a recording emitter: what a rule emits, with no program
//! built, finished, or run.

use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::ShapeExtent;
use tenferro_runtime::program::{
    CoreSemanticOp, ProgramBuildError, ProgramInputSpec, ProgramValue, ProgramValueMetadata,
    SemanticProgramBuilder,
};
use tenferro_runtime::DType;

use super::AdEmitter;
use crate::semantic_extension::AdValue;
use crate::semantic_transform::{linearize_core, vjp_core};

/// Value token of the recorder: an index into its own tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Rv(usize);

/// One emitted operation: the op, its input tokens, and its output token.
type Emitted = (CoreSemanticOp, Vec<Rv>, Rv);

/// Second `AdEmitter`: records every `add_op` and models only the metadata the
/// elementwise rules read (the output of an op has its first input's shape; a
/// `Convert` changes the dtype).
#[derive(Default)]
struct Recorder {
    metadata: Vec<ProgramValueMetadata>,
    ops: Vec<Emitted>,
}

impl Recorder {
    fn value(&mut self, dtype: DType, len: usize) -> Rv {
        self.metadata
            .push(ProgramValueMetadata::new(dtype, [DimExpr::Const(len)]));
        Rv(self.metadata.len() - 1)
    }
}

impl AdEmitter for Recorder {
    type Value = Rv;

    fn add_op(
        &mut self,
        op: CoreSemanticOp,
        inputs: &[Rv],
    ) -> Result<Box<[Rv]>, ProgramBuildError> {
        let first = self.metadata[inputs[0].0].clone();
        let metadata = match &op {
            CoreSemanticOp::Convert { to, .. } => {
                ProgramValueMetadata::from_extents(*to, first.shape().to_vec())
            }
            CoreSemanticOp::Add
            | CoreSemanticOp::Sub
            | CoreSemanticOp::Mul
            | CoreSemanticOp::Div
            | CoreSemanticOp::Neg
            | CoreSemanticOp::Conj => first,
            other => panic!("the recorder does not model the metadata of {other:?}"),
        };
        self.metadata.push(metadata);
        let out = Rv(self.metadata.len() - 1);
        self.ops.push((op, inputs.to_vec(), out));
        Ok(Box::new([out]))
    }

    fn value_metadata(&self, value: Rv) -> Result<&ProgramValueMetadata, ProgramBuildError> {
        Ok(&self.metadata[value.0])
    }

    fn resolved_extents(&self, value: Rv) -> Result<Vec<ShapeExtent<DimExpr>>, ProgramBuildError> {
        Ok(self.metadata[value.0].shape().to_vec())
    }

    fn translate_input_shape_payload(
        &self,
        payload: &[DimExpr],
        _operation_inputs: &mut Vec<Rv>,
    ) -> Vec<DimExpr> {
        payload.to_vec()
    }
}

fn kinds(rec: &Recorder) -> Vec<&CoreSemanticOp> {
    rec.ops.iter().map(|(op, _, _)| op).collect()
}

/// A binary rule's operands: `x`, `y`, their primal output `z`, and the
/// output cotangent `ct`, all of one dtype and length.
fn operands(rec: &mut Recorder, dtype: DType) -> [Rv; 4] {
    [(); 4].map(|()| rec.value(dtype, 3))
}

fn vjp(
    rec: &mut Recorder,
    op: &CoreSemanticOp,
    [x, y, z, ct]: [Rv; 4],
    active: [bool; 2],
) -> Box<[AdValue<Rv>]> {
    vjp_core(op, &[x, y], &[z], &[AdValue::Value(ct)], &active, rec).unwrap()
}

#[test]
fn mul_vjp_emits_one_product_per_input_and_no_conj_for_reals() {
    let mut rec = Recorder::default();
    let [x, y, z, ct] = operands(&mut rec, DType::F64);
    let result = vjp(&mut rec, &CoreSemanticOp::Mul, [x, y, z, ct], [true, true]);
    assert_eq!(kinds(&rec), [&CoreSemanticOp::Mul, &CoreSemanticOp::Mul]);
    // d/dx = ct * y, d/dy = ct * x, in that order.
    assert_eq!(rec.ops[0].1, [ct, y]);
    assert_eq!(rec.ops[1].1, [ct, x]);
    assert_eq!(
        *result,
        [AdValue::Value(rec.ops[0].2), AdValue::Value(rec.ops[1].2)]
    );
}

#[test]
fn mul_vjp_conjugates_both_coefficients_for_complex() {
    let mut rec = Recorder::default();
    let [x, y, z, ct] = operands(&mut rec, DType::C64);
    vjp(&mut rec, &CoreSemanticOp::Mul, [x, y, z, ct], [true, true]);
    assert_eq!(
        kinds(&rec),
        [
            &CoreSemanticOp::Conj,
            &CoreSemanticOp::Conj,
            &CoreSemanticOp::Mul,
            &CoreSemanticOp::Mul
        ]
    );
    assert_eq!(rec.ops[0].1, [y]);
    assert_eq!(rec.ops[1].1, [x]);
    assert_eq!(rec.ops[2].1, [ct, rec.ops[0].2]);
    assert_eq!(rec.ops[3].1, [ct, rec.ops[1].2]);
}

#[test]
fn mul_vjp_returns_absent_for_the_inactive_input() {
    let mut rec = Recorder::default();
    let [x, y, z, ct] = operands(&mut rec, DType::F64);
    let result = vjp(&mut rec, &CoreSemanticOp::Mul, [x, y, z, ct], [true, false]);
    assert_eq!(result[1], AdValue::Absent);
    assert_eq!(result[0], AdValue::Value(rec.ops[0].2));
}

#[test]
fn add_vjp_emits_nothing_it_forwards_the_cotangent() {
    let mut rec = Recorder::default();
    let [x, y, z, ct] = operands(&mut rec, DType::F64);
    let result = vjp(&mut rec, &CoreSemanticOp::Add, [x, y, z, ct], [true, true]);
    assert!(rec.ops.is_empty());
    assert_eq!(*result, [AdValue::Value(ct), AdValue::Value(ct)]);
}

#[test]
fn sub_vjp_negates_only_the_rhs_cotangent() {
    let mut rec = Recorder::default();
    let [x, y, z, ct] = operands(&mut rec, DType::F64);
    let result = vjp(&mut rec, &CoreSemanticOp::Sub, [x, y, z, ct], [true, true]);
    assert_eq!(kinds(&rec), [&CoreSemanticOp::Neg]);
    assert_eq!(rec.ops[0].1, [ct]);
    assert_eq!(*result, [AdValue::Value(ct), AdValue::Value(rec.ops[0].2)]);
}

#[test]
fn div_vjp_emits_the_quotient_rule_in_order() {
    let mut rec = Recorder::default();
    let [x, y, z, ct] = operands(&mut rec, DType::F64);
    vjp(&mut rec, &CoreSemanticOp::Div, [x, y, z, ct], [true, true]);
    // lhs = ct / y; denominator = y * y; rhs = -((ct * x) / denominator).
    assert_eq!(
        kinds(&rec),
        [
            &CoreSemanticOp::Div,
            &CoreSemanticOp::Mul,
            &CoreSemanticOp::Mul,
            &CoreSemanticOp::Div,
            &CoreSemanticOp::Neg
        ]
    );
    assert_eq!(rec.ops[0].1, [ct, y]);
    assert_eq!(rec.ops[1].1, [y, y]);
    assert_eq!(rec.ops[2].1, [ct, x]);
    assert_eq!(rec.ops[3].1, [rec.ops[2].2, rec.ops[1].2]);
}

#[test]
fn mul_linearize_is_the_product_rule() {
    let mut rec = Recorder::default();
    let [x, y, z, dx, dy] = [(); 5].map(|()| rec.value(DType::F64, 3));
    let out = linearize_core(
        &CoreSemanticOp::Mul,
        &[x, y],
        &[z],
        &[AdValue::Value(dx), AdValue::Value(dy)],
        &mut rec,
    )
    .unwrap();
    assert_eq!(
        kinds(&rec),
        [
            &CoreSemanticOp::Mul,
            &CoreSemanticOp::Mul,
            &CoreSemanticOp::Add
        ]
    );
    assert_eq!(rec.ops[0].1, [dx, y]);
    assert_eq!(rec.ops[1].1, [dy, x]);
    assert_eq!(rec.ops[2].1, [rec.ops[0].2, rec.ops[1].2]);
    assert_eq!(*out, [AdValue::Value(rec.ops[2].2)]);
}

/// The recorder and the concrete builder see the same rule: same operation
/// count for the same call, so the recorded sequence is the program's.
#[test]
fn recorder_and_concrete_builder_agree_on_the_emitted_operation_count() {
    let mut rec = Recorder::default();
    let [x, y, z, ct] = operands(&mut rec, DType::C64);
    vjp(&mut rec, &CoreSemanticOp::Div, [x, y, z, ct], [true, true]);

    let mut builder = SemanticProgramBuilder::new();
    let [bx, by, bz, bct]: [ProgramValue; 4] = [(); 4].map(|()| {
        builder
            .input(ProgramInputSpec::new(DType::C64, [DimExpr::Const(3)]))
            .unwrap()
    });
    let before = builder.operation_count();
    vjp_core(
        &CoreSemanticOp::Div,
        &[bx, by],
        &[bz],
        &[AdValue::Value(bct)],
        &[true, true],
        &mut builder,
    )
    .unwrap();
    assert_eq!(builder.operation_count() - before, rec.ops.len());
}
