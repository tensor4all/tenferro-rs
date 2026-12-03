//! The contribution's own contract surface: payload identity, output metadata, and the
//! pattern constructors that guard it.
//!
//! Every other test in this crate reaches the operations through the runtime, which
//! answers the metadata query from the compiled program's own view. These tests ask the
//! operation directly, because the same code is what a downstream planner calls when it
//! admits an extension into a program: a wrong dtype, a rank the label list does not
//! describe, or a pattern that names an output label no operand carries has to be a typed
//! refusal rather than an approximation.

use std::any::TypeId;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::sync::Arc;

use tenferro_ad::extension::ExtensionOp;
use tenferro_df64_proof::extension::{
    Df64Einsum, Df64EinsumJvp, Df64EinsumVjp, Df64Expand, Df64FromF64, Df64Qr, Df64QrJvp,
    Df64QrVjp, Df64ToF64, Df64Total, DF64_OPS_FAMILY, DF64_SCALAR_IDENTITY,
};
use tenferro_df64_proof::Df64;
use tenferro_ops::{ExtensionShapeContext, SymDim};
use tenferro_tensor::DType;

/// The dtype this contribution declares for its own scalar.
fn df64_dtype() -> DType {
    DType::External(TypeId::of::<Df64>())
}

/// Ask one operation for its output metadata, with a context already bound to its inputs.
fn infer<F>(
    op: &F,
    dtypes: &[DType],
    shapes: &[&[SymDim]],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>>
where
    F: ExtensionOp,
{
    let mut ctx = ExtensionShapeContext::new_for_inference(DF64_OPS_FAMILY, dtypes, shapes);
    op.infer_output_meta(&mut ctx)
}

/// Hash one operation's payload order-independently of the hasher's seed.
fn payload_hash(op: &dyn ExtensionOp) -> u64 {
    let mut hasher = DefaultHasher::new();
    op.payload_hash(&mut hasher);
    hasher.finish()
}

/// Two instances of the same payload-free operation are the same operation.
fn assert_payload_free_identity(op: &dyn ExtensionOp, twin: &dyn ExtensionOp) {
    assert!(
        op.payload_eq(twin),
        "the same payload-free operation is equal"
    );
    assert_eq!(payload_hash(op), payload_hash(twin), "and hashes alike");
}

fn scalar() -> &'static [SymDim] {
    // `SymDim` is a runtime description of an extent, so the empty shape is a scalar.
    static EMPTY: [SymDim; 0] = [];
    &EMPTY
}

#[test]
fn the_payload_free_operations_are_equal_to_themselves_and_unequal_to_another_family() {
    // The macro-generated identity is one implementation for the operations that carry no
    // payload: family identity and scalar identity are all they declare, so any two
    // instances are the same operation.
    let total = Df64Total;
    let total_again = Df64Total;
    assert_payload_free_identity(&total, &total_again);
    assert_payload_free_identity(&Df64Qr, &Df64Qr);
    assert_payload_free_identity(&Df64QrJvp, &Df64QrJvp);
    assert_payload_free_identity(&Df64FromF64, &Df64FromF64);
    assert_payload_free_identity(&Df64ToF64, &Df64ToF64);

    // A different operation in the same family is not equal to it: the downcast fails
    // rather than comparing only the family.
    assert!(!total.payload_eq(&Df64Qr));

    // The clone keeps the concrete type, so the clone is also the same operation.
    let cloned = total.clone_arc();
    assert!(total.payload_eq(cloned.as_ref()));
    assert_eq!(cloned.family_id(), DF64_OPS_FAMILY);
    assert_eq!(cloned.scalar_identity(), Some(DF64_SCALAR_IDENTITY));
}

#[test]
fn the_broadcast_carries_its_shape_in_its_payload_identity() {
    // The broadcast is the one payload-carrying operation whose payload is only a shape,
    // so its equality has to look at the shape: a program that broadcasts to `[2, 3]` is
    // not the program that broadcasts to `[3, 2]`.
    let operand = Df64Expand::new(vec![2, 3]);
    let same = Df64Expand::new(vec![2, 3]);
    let transposed = Df64Expand::new(vec![3, 2]);

    assert!(
        operand.payload_eq(&same),
        "the same shape is the same payload"
    );
    assert!(
        !operand.payload_eq(&transposed),
        "a different shape is a different payload"
    );
    // A different operation is not equal, so the downcast can fail.
    assert!(!operand.payload_eq(&Df64Qr));

    // The hash reads the shape too, or two plans would collide in the cache.
    assert_eq!(payload_hash(&operand), payload_hash(&same));
    assert_ne!(payload_hash(&operand), payload_hash(&transposed));
}

#[test]
fn the_contraction_operations_carry_their_pattern_in_their_payload_identity() {
    // A contraction's payload is its label lists, so the adjoint and the tangent must
    // compare them: two patterns over the same labels are one operation, and a different
    // pattern is a different one even though the family and arity match.
    let adjoint = Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("a contraction");
    let adjoint_again = Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("a contraction");
    let other_adjoint = Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[1, 2]).expect("a contraction");
    assert_payload_free_identity(&adjoint, &adjoint_again);
    assert!(!adjoint.payload_eq(&other_adjoint));
    assert!(!adjoint.payload_eq(&Df64Qr));

    // The tangent's payload also holds which operands carry a tangent, so a tangent on
    // the first operand is not the tangent on the second.
    let tangent =
        Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true, false]).expect("a tangent");
    let tangent_again =
        Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true, false]).expect("a tangent");
    let other_tangent =
        Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[false, true]).expect("a tangent");
    assert_payload_free_identity(&tangent, &tangent_again);
    assert!(
        !tangent.payload_eq(&other_tangent),
        "the tangent mask is part of the payload"
    );
    assert_ne!(payload_hash(&tangent), payload_hash(&other_tangent));
}

#[test]
fn the_contraction_constructors_refuse_a_pattern_the_contribution_cannot_execute() {
    // An output label no operand carries has no extent to infer, so the constructor
    // refuses it instead of building an operation the body would have to guess at.
    let error = Df64Einsum::new_nary(&[&[0, 1], &[1, 2]], &[0, 3])
        .expect_err("an output label outside the operands");
    assert!(
        error.to_string().contains("appear in at least one operand"),
        "{error}"
    );

    // A repeated output label would make the output's rank ambiguous.
    let error =
        Df64Einsum::new_nary(&[&[0, 1], &[1, 2]], &[0, 0]).expect_err("a repeated output label");
    assert!(error.to_string().contains("repeats"), "{error}");

    // The adjoint and the tangent validate through the same constructor, so the same
    // pattern is refused there too rather than reaching the body.
    assert!(Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 3]).is_err());
    assert!(Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 3], &[true, true]).is_err());

    // A tangent mask that does not name one entry per operand cannot be read.
    let error =
        Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true]).expect_err("a short tangent mask");
    assert!(
        error.to_string().contains("one entry per operand"),
        "{error}"
    );

    // A tangent with no tangent at all has nothing to differentiate.
    let error = Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[false, false])
        .expect_err("no operand carries a tangent");
    assert!(
        error
            .to_string()
            .contains("at least one operand must carry a tangent"),
        "{error}"
    );

    // A three-operand pattern has no pairwise label list, which the adjoint and tangent
    // helpers ask for before they contract.
    let wide = Df64Einsum::new_nary(&[&[0, 1], &[1, 2], &[2, 3]], &[0, 3])
        .expect("a three-operand contraction");
    assert!(wide.labels().is_none());
}

#[test]
fn the_broadcast_infers_its_declared_shape_and_refuses_a_preset_input() {
    let external = df64_dtype();
    let shapes: &[&[SymDim]] = &[scalar()];
    let inferred = infer(&Df64Expand::new(vec![2, 3]), &[external], shapes)
        .expect("the broadcast infers from its own shape");
    assert_eq!(inferred.len(), 1);
    assert_eq!(inferred[0].0, external);
    assert_eq!(
        inferred[0].1,
        vec![SymDim::from(2), SymDim::from(3)],
        "the broadcast declares the extent it was built with"
    );

    // The broadcast is defined over the external scalar; a preset input is refused with
    // the contribution's own message rather than coerced.
    let error = infer(&Df64Expand::new(vec![2]), &[DType::F64], shapes)
        .expect_err("a preset input is not the external scalar");
    assert!(
        error
            .to_string()
            .contains("df64_expand takes an externally defined scalar"),
        "{error}"
    );
}

#[test]
fn the_factorization_adjoint_infers_the_dtype_and_shape_of_its_factor() {
    let external = df64_dtype();
    let one: &[SymDim] = &[SymDim::from(1), SymDim::from(1)];
    let shapes: &[&[SymDim]] = &[one, one, one];

    let inferred = infer(&Df64QrVjp::of(true, true), &[external], shapes)
        .expect("the adjoint infers from its factor");
    assert_eq!(inferred.len(), 1);
    assert_eq!(inferred[0].0, external);
    assert_eq!(inferred[0].1, vec![SymDim::from(1), SymDim::from(1)]);

    let error = infer(&Df64QrVjp::of(false, true), &[DType::F64], shapes)
        .expect_err("the adjoint takes the external scalar");
    assert!(
        error
            .to_string()
            .contains("df64_qr_vjp takes an externally defined scalar"),
        "{error}"
    );
}

#[test]
fn the_contraction_infers_each_output_extent_from_the_operand_that_names_it() {
    let external = df64_dtype();
    let lhs: &[SymDim] = &[SymDim::from(2), SymDim::from(3)];
    let rhs: &[SymDim] = &[SymDim::from(3), SymDim::from(4)];
    let shapes: &[&[SymDim]] = &[lhs, rhs];
    let op = Df64Einsum::new(&[0, 1], &[1, 2], &[0, 2]).expect("a matrix contraction");

    let inferred = infer(&op, &[external, external], shapes).expect("the contraction infers");
    assert_eq!(inferred.len(), 1);
    assert_eq!(inferred[0].0, external);
    // The free labels come from the operands that name them: rows of the left, columns of
    // the right.
    assert_eq!(
        inferred[0].1,
        vec![SymDim::from(2), SymDim::from(4)],
        "each output extent is the one its operand declares"
    );

    // Every operand must carry the same scalar; a preset operand is refused.
    let error = infer(&op, &[external, DType::F64], shapes)
        .expect_err("a preset operand is not the external scalar");
    assert!(
        error
            .to_string()
            .contains("every operand must carry the same scalar"),
        "{error}"
    );

    // The label list has to describe the operand's rank, or the extent lookup is wrong.
    let flat: &[SymDim] = &[SymDim::from(6)];
    let error = infer(&op, &[external, external], &[lhs, flat])
        .expect_err("a rank the label list does not describe");
    let message = error.to_string();
    assert!(
        message.contains("rank") || message.contains("2") || message.contains("1"),
        "{message}"
    );
}

#[test]
fn the_contraction_adjoint_and_tangent_infer_one_shape_per_operand() {
    let external = df64_dtype();
    let lhs: &[SymDim] = &[SymDim::from(2), SymDim::from(3)];
    let rhs: &[SymDim] = &[SymDim::from(3), SymDim::from(4)];
    let out: &[SymDim] = &[SymDim::from(2), SymDim::from(4)];
    let shapes: &[&[SymDim]] = &[lhs, rhs, out];

    // The adjoint's output is the gradient of each operand, so it reports one shape per
    // operand in operand order.
    let adjoint = Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("a contraction");
    let inferred =
        infer(&adjoint, &[external, external, external], shapes).expect("the adjoint infers");
    assert_eq!(inferred.len(), 2);
    assert_eq!(inferred[0].1, vec![SymDim::from(2), SymDim::from(3)]);
    assert_eq!(inferred[1].1, vec![SymDim::from(3), SymDim::from(4)]);

    let error = infer(&adjoint, &[DType::F64, external, external], shapes)
        .expect_err("the adjoint takes the external scalar");
    assert!(
        error
            .to_string()
            .contains("df64_einsum_vjp takes an externally defined scalar"),
        "{error}"
    );

    // The tangent infers the operands' shapes first, then the output's extent per label.
    let tangent =
        Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true, false]).expect("a tangent");
    let inferred =
        infer(&tangent, &[external, external, external], shapes).expect("the tangent infers");
    assert_eq!(inferred[0].1, vec![SymDim::from(2), SymDim::from(4)]);

    let error = infer(&tangent, &[DType::F64, external, external], shapes)
        .expect_err("the tangent takes the external scalar");
    assert!(
        error
            .to_string()
            .contains("df64_einsum_jvp takes an externally defined scalar"),
        "{error}"
    );

    // A tangent's label list must describe its operand's rank before the extent lookup.
    let flat: &[SymDim] = &[SymDim::from(6)];
    let error = infer(&tangent, &[external, external, external], &[lhs, flat, out])
        .expect_err("a rank the label list does not describe");
    let message = error.to_string();
    assert!(
        message.contains("rank") || message.contains("2") || message.contains("1"),
        "{message}"
    );
}

#[test]
fn the_operations_declare_the_contribution_family_and_scalar() {
    // The planning config and the runtime key operations by these two names, so every
    // operation reports the same family and the same stable scalar identity.
    let operations: Vec<Arc<dyn ExtensionOp>> = vec![
        Arc::new(Df64Total),
        Arc::new(Df64Expand::new(vec![1])),
        Arc::new(Df64Qr),
        Arc::new(Df64ToF64),
        Arc::new(Df64FromF64),
        Arc::new(Df64QrJvp),
        Arc::new(Df64QrVjp::of(true, false)),
        Arc::new(Df64Einsum::new(&[0, 1], &[1, 2], &[0, 2]).expect("a contraction")),
        Arc::new(Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("a contraction")),
        Arc::new(
            Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true, false]).expect("a tangent"),
        ),
    ];
    for operation in &operations {
        assert_eq!(operation.family_id(), DF64_OPS_FAMILY);
        assert_eq!(operation.scalar_identity(), Some(DF64_SCALAR_IDENTITY));
    }
}
