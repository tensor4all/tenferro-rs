//! #2602: eager AD, value extraction and leaf construction are `EagerSession`
//! methods. These tests pin the contracts the move had to keep: runtime
//! membership of every operand and seed is checked before anything is
//! materialized or a gradient slot is written, inactive inputs, higher-order
//! derivatives, gradient accumulation, seeded backward, and the cross-runtime
//! copy that replaced `detach_into`.

use std::sync::Arc;

use tenferro_ad::{EagerRuntime, EagerTensor, Error, Tensor};
use tenferro_cpu::CpuEngine;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn scalar(value: f64) -> Tensor {
    Tensor::from_vec_col_major(vec![], vec![value]).expect("scalar")
}

fn vector(values: &[f64]) -> Tensor {
    Tensor::from_vec_col_major(vec![values.len()], values.to_vec()).expect("vector")
}

fn values(t: &EagerTensor) -> Vec<f64> {
    t.value()
        .expect("value")
        .as_slice::<f64>()
        .expect("f64")
        .to_vec()
}

fn grad_of(x: &EagerTensor) -> Option<Vec<f64>> {
    x.grad()
        .expect("gradient slot")
        .map(|g| g.as_slice::<f64>().expect("f64").to_vec())
}

fn is_context_mismatch<T: std::fmt::Debug>(result: Result<T, Error>) -> bool {
    matches!(result, Err(Error::ContextMismatch { .. }))
}

/// `sum(x * x)` recorded in `ctx`.
fn square_sum(ctx: &Arc<EagerRuntime>, x: &EagerTensor) -> EagerTensor {
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let y = s.mul(x, x)?;
        s.reduce_sum(&y, None)
    })
    .expect("forward")
}

#[test]
fn every_entry_point_rejects_a_foreign_operand_before_writing_gradients() -> TestResult {
    let ctx_a = EagerRuntime::new()?;
    let ctx_b = EagerRuntime::new()?;
    let x_a = ctx_a.variable_from(vector(&[2.0, 3.0]))?;
    let x_b = ctx_b.variable_from(vector(&[5.0, 7.0]))?;
    let loss_a = square_sum(&ctx_a, &x_a);
    let seed_b = ctx_b.constant_from(scalar(1.0))?;
    let tangent_b = ctx_b.constant_from(vector(&[1.0, 1.0]))?;
    let mut engine = CpuEngine::serial();

    // A session of runtime B rejects runtime A's output, wrt and value.
    ctx_b.with_eager_session(&mut engine, |s| {
        assert!(is_context_mismatch(s.backward(&loss_a)));
        assert!(is_context_mismatch(s.backward_with(&loss_a, &seed_b)));
        assert!(is_context_mismatch(s.grad(&loss_a, &x_a)));
        assert!(is_context_mismatch(s.grad_optional(&loss_a, &x_b)));
        assert!(is_context_mismatch(s.vjp(&loss_a, &x_a, &seed_b)));
        assert!(is_context_mismatch(s.vjp_optional(&loss_a, &x_a, &seed_b)));
        assert!(is_context_mismatch(s.jvp(&loss_a, &x_a, &tangent_b)));
        assert!(is_context_mismatch(
            s.jvp_optional(&loss_a, &x_a, &tangent_b)
        ));
        assert!(is_context_mismatch(s.detach(&x_a)));
        assert!(is_context_mismatch(s.duplicate_value(&x_a)));
        Ok::<_, Error>(())
    })?;

    // A session of runtime A rejects a foreign wrt, seed or tangent.
    ctx_a.with_eager_session(&mut engine, |s| {
        assert!(is_context_mismatch(s.grad(&loss_a, &x_b)));
        assert!(is_context_mismatch(s.backward_with(&loss_a, &seed_b)));
        assert!(is_context_mismatch(s.vjp(&loss_a, &x_a, &seed_b)));
        assert!(is_context_mismatch(s.jvp(&loss_a, &x_a, &tangent_b)));
        Ok::<_, Error>(())
    })?;

    // Nothing was accumulated in either runtime.
    assert_eq!(grad_of(&x_a), None);
    assert_eq!(grad_of(&x_b), None);
    Ok(())
}

#[test]
fn runtime_membership_is_checked_before_the_scalar_seed_is_built() -> TestResult {
    // The removed `EagerRuntime::grad_optional` built and materialized the
    // all-ones seed before checking runtimes; the session checks first, so a
    // foreign non-scalar output reports the runtime, not its shape.
    let ctx_a = EagerRuntime::new()?;
    let ctx_b = EagerRuntime::new()?;
    let x_a = ctx_a.variable_from(vector(&[1.0, 2.0]))?;
    let non_scalar_a = ctx_a.with_eager_session(&mut CpuEngine::serial(), |s| s.mul(&x_a, &x_a))?;
    ctx_b.with_eager_session(&mut CpuEngine::serial(), |s| {
        assert!(is_context_mismatch(s.grad_optional(&non_scalar_a, &x_a)));
        assert!(is_context_mismatch(s.backward(&non_scalar_a)));
        Ok::<_, Error>(())
    })?;
    // In its own runtime the same output is a non-scalar error.
    let error = ctx_a
        .with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&non_scalar_a))
        .expect_err("non-scalar backward");
    assert!(matches!(error, Error::NonScalarGrad { .. }), "{error:?}");
    Ok(())
}

#[test]
fn inactive_inputs_are_none_for_optional_forms_and_errors_otherwise() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(scalar(3.0))?;
    let y = ctx.variable_from(scalar(4.0))?;
    let c = ctx.constant_from(scalar(5.0))?;
    let seed = ctx.constant_from(scalar(1.0))?;
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let loss = s.mul(&y, &y)?;
        assert!(s.grad_optional(&loss, &x)?.is_none());
        assert!(s.grad_optional(&loss, &c)?.is_none());
        assert!(s.vjp_optional(&loss, &x, &seed)?.is_none());
        assert!(s.jvp_optional(&loss, &x, &seed)?.is_none());
        for error in [
            s.grad(&loss, &x).expect_err("inactive grad"),
            s.vjp(&loss, &x, &seed).expect_err("inactive vjp"),
            s.jvp(&loss, &x, &seed).expect_err("inactive jvp"),
        ] {
            assert!(error.to_string().contains("wrt"), "{error}");
        }
        // The active input is unaffected.
        assert_eq!(values(&s.grad(&loss, &y)?), [8.0]);
        Ok::<_, Error>(())
    })?;
    assert_eq!(grad_of(&x), None, "functional transforms touch no slot");
    assert_eq!(grad_of(&y), None, "functional transforms touch no slot");
    Ok(())
}

#[test]
fn functional_gradients_compose_to_higher_order() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(scalar(3.0))?;
    let tangent = ctx.constant_from(scalar(1.0))?;
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let x2 = s.mul(&x, &x)?;
        let y = s.mul(&x2, &x)?; // x^3
        let dy = s.grad(&y, &x)?; // 3x^2 = 27
        assert_eq!(values(&dy), [27.0]);
        let d2y = s.grad(&dy, &x)?; // 6x = 18
        assert_eq!(values(&d2y), [18.0]);
        let hvp = s.jvp(&dy, &x, &tangent)?; // forward-over-reverse: 6x = 18
        assert_eq!(values(&hvp), [18.0]);
        Ok::<_, Error>(())
    })?;
    Ok(())
}

#[test]
fn backward_accumulates_until_cleared() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(vector(&[1.0, 2.0]))?;
    let mut engine = CpuEngine::serial();
    for _ in 0..2 {
        let loss = square_sum(&ctx, &x);
        ctx.with_eager_session(&mut engine, |s| s.backward(&loss))?;
    }
    assert_eq!(grad_of(&x), Some(vec![4.0, 8.0]));
    x.clear_grad()?;
    assert_eq!(grad_of(&x), None);
    // Forward and backward in one session.
    ctx.with_eager_session(&mut engine, |s| {
        let y = s.mul(&x, &x)?;
        let loss = s.reduce_sum(&y, None)?;
        s.backward(&loss)
    })?;
    assert_eq!(grad_of(&x), Some(vec![2.0, 4.0]));
    Ok(())
}

#[test]
fn seeded_backward_scales_by_the_seed_and_rejects_a_bad_seed_without_writing() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(vector(&[2.0, 3.0]))?;
    let seed = ctx.constant_from(vector(&[1.0, 2.0]))?;
    let wrong_shape = ctx.constant_from(vector(&[1.0, 2.0, 3.0]))?;
    let mut engine = CpuEngine::serial();
    let y = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;
    ctx.with_eager_session(&mut engine, |s| s.backward_with(&y, &seed))?;
    assert_eq!(grad_of(&x), Some(vec![4.0, 12.0]));
    let error = ctx
        .with_eager_session(&mut engine, |s| s.backward_with(&y, &wrong_shape))
        .expect_err("seed shape mismatch");
    assert!(!matches!(error, Error::ContextMismatch { .. }), "{error:?}");
    assert_eq!(
        grad_of(&x),
        Some(vec![4.0, 12.0]),
        "a rejected seed writes nothing"
    );
    Ok(())
}

#[test]
fn value_extraction_borrows_copies_or_consumes() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(vector(&[1.0, -2.0]))?;
    let mut engine = CpuEngine::serial();
    let (copy, detached) = ctx.with_eager_session(&mut engine, |s| {
        Ok::<_, Error>((s.duplicate_value(&x)?, s.detach(&x)?))
    })?;
    // Borrowing: `value()` reads in place; copying: an independent tensor.
    assert_eq!(copy.as_slice::<f64>()?, values(&x).as_slice());
    assert_ne!(
        copy.as_slice::<f64>()?.as_ptr(),
        x.value()?.as_slice::<f64>()?.as_ptr()
    );
    // Detach: same runtime and value, no gradient flow.
    assert_eq!(detached.ctx_id(), x.ctx_id());
    assert!(!detached.tracks_grad());
    assert_eq!(values(&detached), values(&x));
    // Consuming: a unique untracked handle hands its allocation back.
    let unique = ctx.constant_from(vector(&[4.0]))?;
    let owned = unique.into_value().expect("unique handle");
    assert_eq!(owned.as_slice::<f64>()?, &[4.0]);
    Ok(())
}

#[test]
fn cross_runtime_copy_replaces_detach_into() -> TestResult {
    let ctx_a = EagerRuntime::new()?;
    let ctx_b = EagerRuntime::new()?;
    let x = ctx_a.variable_from(vector(&[1.0, 2.0]))?;
    let mut engine = CpuEngine::serial();
    let copy = ctx_a.with_eager_session(&mut engine, |s| s.duplicate_value(&x))?;
    let imported = ctx_b.with_eager_session(&mut engine, |s| s.constant_from(copy))?;
    assert_eq!(imported.ctx_id(), ctx_b.id());
    assert!(!imported.tracks_grad());
    assert_eq!(values(&imported), [1.0, 2.0]);
    // The imported leaf takes part in runtime B; the source stays in A.
    let z = ctx_b.with_eager_session(&mut engine, |s| s.add(&imported, &imported))?;
    assert_eq!(values(&z), [2.0, 4.0]);
    let loss = square_sum(&ctx_a, &x);
    ctx_a.with_eager_session(&mut engine, |s| s.backward(&loss))?;
    assert_eq!(grad_of(&x), Some(vec![2.0, 4.0]));
    Ok(())
}

#[test]
fn engine_free_and_session_leaf_constructors_agree_on_host_tensors() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let engine_free_constant = ctx.constant_from(vector(&[1.0, 2.0]))?;
    let engine_free_variable = ctx.variable_from(vector(&[1.0, 2.0]))?;
    let (constant, uploaded, variable) = ctx.with_eager_session(&mut engine, |s| {
        Ok::<_, Error>((
            s.constant_from(vector(&[1.0, 2.0]))?,
            s.constant_from_host(vector(&[1.0, 2.0]))?,
            s.variable_from(vector(&[1.0, 2.0]))?,
        ))
    })?;
    for leaf in [&engine_free_constant, &constant, &uploaded] {
        assert_eq!(values(leaf), [1.0, 2.0]);
        assert!(!leaf.tracks_grad());
    }
    for leaf in [&engine_free_variable, &variable] {
        assert_eq!(values(leaf), [1.0, 2.0]);
        assert!(leaf.tracks_grad());
    }
    Ok(())
}

#[test]
fn the_session_lends_one_engine_for_concrete_work() -> TestResult {
    use tenferro_tensor::TensorRead;

    let ctx = EagerRuntime::new()?;
    let host = vector(&[1.0, -2.0]);
    let copy = ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        s.engine()
            .to_contiguous_read(TensorRead::from_tensor(&host))
            .map_err(Error::from)
    })?;
    assert_eq!(copy.as_slice::<f64>()?, &[1.0, -2.0]);
    Ok(())
}

/// Assert `result` is value-only: exact numerical value, `tracks_grad() == false`,
/// and no derivative history back to `wrt` after exiting `no_grad`.
fn assert_value_only_derivative(
    ctx: &Arc<EagerRuntime>,
    engine: &mut CpuEngine,
    result: &EagerTensor,
    wrt: &EagerTensor,
    expected: &[f64],
    label: &str,
) -> TestResult {
    assert_eq!(values(result), expected, "{label}: value");
    assert!(!result.tracks_grad(), "{label}: tracks_grad must be false");
    ctx.with_eager_session(engine, |s| {
        assert!(
            s.grad_optional(result, wrt)?.is_none(),
            "{label}: grad_optional must be None after guard exit"
        );
        let err = s
            .grad(result, wrt)
            .expect_err("strict grad on guarded result must report inactive wrt");
        assert!(err.to_string().contains("wrt"), "{label}: {err}");
        let seed = ctx.constant_from(scalar(1.0))?;
        assert!(
            s.vjp_optional(result, wrt, &seed)?.is_none(),
            "{label}: vjp_optional must be None"
        );
        assert!(
            s.jvp_optional(result, wrt, &seed)?.is_none(),
            "{label}: jvp_optional must be None"
        );
        Ok::<_, Error>(())
    })?;
    Ok(())
}

#[test]
fn no_grad_contract_regression_table_strict_and_optional() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0))?;
    let v = ctx.constant_from(scalar(2.0))?;
    let (y, dy) = ctx.with_eager_session(&mut engine, |s| {
        let y = s.mul(&x, &x)?;
        let dy = s.grad(&y, &x)?;
        Ok::<_, Error>((y, dy))
    })?;
    assert_eq!(values(&dy), [6.0]);
    assert!(dy.tracks_grad());

    // Inside `no_grad`, every present derivative result is value-only.
    let (
        g_strict,
        g_opt,
        vjp_strict,
        vjp_opt,
        jvp_strict,
        jvp_opt,
        jvp_dy_strict,
        jvp_dy_opt,
        jvp_id_strict,
        jvp_id_opt,
        g_id_strict,
        vjp_id_strict,
        ordinary_mul,
    ) = {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| {
            let g_strict = s.grad(&y, &x)?;
            let g_opt = s.grad_optional(&y, &x)?.expect("active grad_optional");
            let vjp_strict = s.vjp(&y, &x, &v)?;
            let vjp_opt = s.vjp_optional(&y, &x, &v)?.expect("active vjp_optional");
            let jvp_strict = s.jvp(&y, &x, &v)?;
            let jvp_opt = s.jvp_optional(&y, &x, &v)?.expect("active jvp_optional");
            let jvp_dy_strict = s.jvp(&dy, &x, &v)?;
            let jvp_dy_opt = s.jvp_optional(&dy, &x, &v)?.expect("active jvp(dy)");
            let jvp_id_strict = s.jvp(&x, &x, &v)?;
            let jvp_id_opt = s.jvp_optional(&x, &x, &v)?.expect("active jvp(x,x)");
            let g_id_strict = s.grad(&x, &x)?;
            let vjp_id_strict = s.vjp(&x, &x, &v)?;
            let ordinary_mul = s.mul(&x, &x)?;
            Ok::<_, Error>((
                g_strict,
                g_opt,
                vjp_strict,
                vjp_opt,
                jvp_strict,
                jvp_opt,
                jvp_dy_strict,
                jvp_dy_opt,
                jvp_id_strict,
                jvp_id_opt,
                g_id_strict,
                vjp_id_strict,
                ordinary_mul,
            ))
        })?
    };

    // After leaving the guard, all guarded results stay disconnected.
    assert_value_only_derivative(&ctx, &mut engine, &g_strict, &x, &[6.0], "grad(y,x)")?;
    assert_value_only_derivative(&ctx, &mut engine, &g_opt, &x, &[6.0], "grad_optional(y,x)")?;
    assert_value_only_derivative(&ctx, &mut engine, &vjp_strict, &x, &[12.0], "vjp(y,x,v)")?;
    assert_value_only_derivative(
        &ctx,
        &mut engine,
        &vjp_opt,
        &x,
        &[12.0],
        "vjp_optional(y,x,v)",
    )?;
    assert_value_only_derivative(&ctx, &mut engine, &jvp_strict, &x, &[12.0], "jvp(y,x,v)")?;
    assert_value_only_derivative(
        &ctx,
        &mut engine,
        &jvp_opt,
        &x,
        &[12.0],
        "jvp_optional(y,x,v)",
    )?;
    assert_value_only_derivative(&ctx, &mut engine, &jvp_dy_strict, &x, &[4.0], "jvp(dy,x,v)")?;
    assert_value_only_derivative(
        &ctx,
        &mut engine,
        &jvp_dy_opt,
        &x,
        &[4.0],
        "jvp_optional(dy,x,v)",
    )?;
    assert_value_only_derivative(&ctx, &mut engine, &jvp_id_strict, &x, &[2.0], "jvp(x,x,v)")?;
    assert_value_only_derivative(
        &ctx,
        &mut engine,
        &jvp_id_opt,
        &x,
        &[2.0],
        "jvp_optional(x,x,v)",
    )?;
    assert_value_only_derivative(&ctx, &mut engine, &g_id_strict, &x, &[1.0], "grad(x,x)")?;
    assert_value_only_derivative(&ctx, &mut engine, &vjp_id_strict, &x, &[2.0], "vjp(x,x,v)")?;
    assert_value_only_derivative(
        &ctx,
        &mut engine,
        &ordinary_mul,
        &x,
        &[9.0],
        "ordinary mul(x,x)",
    )?;

    // Original tensors were never detached in place; a fresh recorded `grad(y,x)`
    // after exit still records and gives 2 on the second derivative.
    assert!(x.tracks_grad());
    assert!(y.tracks_grad());
    assert!(dy.tracks_grad());
    ctx.with_eager_session(&mut engine, |s| {
        let fresh_dy = s.grad(&y, &x)?;
        assert!(fresh_dy.tracks_grad());
        assert_eq!(values(&fresh_dy), [6.0]);
        let d2y = s.grad(&fresh_dy, &x)?;
        assert_eq!(values(&d2y), [2.0]);
        let d2y_orig = s.grad(&dy, &x)?;
        assert_eq!(values(&d2y_orig), [2.0]);
        Ok::<_, Error>(())
    })?;
    assert_eq!(grad_of(&x), None, "functional calls leave leaf slots empty");
    Ok(())
}

#[test]
fn no_grad_allows_backward_accumulation_and_wins_over_capture_trace() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0))?;
    let v = ctx.constant_from(scalar(2.0))?;
    let y = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;

    // `backward` and `backward_with` still accumulate inside `no_grad`.
    {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| {
            s.backward(&y)?;
            assert_eq!(grad_of(&x), Some(vec![6.0]));
            s.backward_with(&y, &v)?;
            assert_eq!(grad_of(&x), Some(vec![18.0]));
            Ok::<_, Error>(())
        })?;
    }

    // `no_grad` wins over `capture_trace()` in BOTH nesting orders, for BOTH
    // ordinary eager ops and derivative calls.
    let (op_nc, grad_nc, jvp_nc) = {
        let _no_grad = ctx.no_grad();
        let _capture = ctx.capture_trace();
        ctx.with_eager_session(&mut engine, |s| {
            Ok::<_, Error>((s.mul(&x, &x)?, s.grad(&y, &x)?, s.jvp(&y, &x, &v)?))
        })?
    };
    let (op_cn, grad_cn, jvp_cn) = {
        let _capture = ctx.capture_trace();
        let _no_grad = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| {
            Ok::<_, Error>((s.mul(&x, &x)?, s.grad(&y, &x)?, s.jvp(&y, &x, &v)?))
        })?
    };
    for (label, tensor, expected) in [
        ("no_grad>capture op", &op_nc, &[9.0][..]),
        ("no_grad>capture grad", &grad_nc, &[6.0][..]),
        ("no_grad>capture jvp", &jvp_nc, &[12.0][..]),
        ("capture>no_grad op", &op_cn, &[9.0][..]),
        ("capture>no_grad grad", &grad_cn, &[6.0][..]),
        ("capture>no_grad jvp", &jvp_cn, &[12.0][..]),
    ] {
        assert_value_only_derivative(&ctx, &mut engine, tensor, &x, expected, label)?;
    }

    // Nested `no_grad` guards only restore recording when the outermost drops.
    {
        let outer = ctx.no_grad();
        {
            let _inner = ctx.no_grad();
            let inside_inner = ctx.with_eager_session(&mut engine, |s| s.grad(&y, &x))?;
            assert!(!inside_inner.tracks_grad());
        }
        let still_outer = ctx.with_eager_session(&mut engine, |s| s.grad(&y, &x))?;
        assert!(!still_outer.tracks_grad());
        drop(outer);
    }
    let after_outer = ctx.with_eager_session(&mut engine, |s| s.grad(&y, &x))?;
    assert!(after_outer.tracks_grad());

    // Early error return inside `no_grad` restores recording.
    let wrong_seed = ctx.constant_from(vector(&[1.0, 2.0]))?;
    fn early_err(
        ctx: &Arc<EagerRuntime>,
        engine: &mut CpuEngine,
        y: &EagerTensor,
        x: &EagerTensor,
        wrong_seed: &EagerTensor,
    ) -> Result<EagerTensor, Error> {
        let _guard = ctx.no_grad();
        let bad = ctx.with_eager_session(engine, |s| s.vjp(y, x, wrong_seed))?;
        Ok(bad)
    }
    assert!(early_err(&ctx, &mut engine, &y, &x, &wrong_seed).is_err());
    let after_err = ctx.with_eager_session(&mut engine, |s| s.grad(&y, &x))?;
    assert!(after_err.tracks_grad());
    Ok(())
}

#[test]
fn no_grad_contract_holds_across_cache_warming_orders_and_tracked_seeds() -> TestResult {
    // Order A: warm recorded first, then call under `no_grad`.
    {
        let ctx = EagerRuntime::new()?;
        let mut engine = CpuEngine::serial();
        let x = ctx.variable_from(scalar(3.0))?;
        let y = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;
        let s_tracked = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;

        let warm_g = ctx.with_eager_session(&mut engine, |s| s.grad(&y, &x))?;
        let warm_vjp = ctx.with_eager_session(&mut engine, |s| s.vjp(&y, &x, &s_tracked))?;
        let warm_jvp = ctx.with_eager_session(&mut engine, |s| s.jvp(&y, &x, &s_tracked))?;
        assert!(warm_g.tracks_grad());
        assert!(warm_vjp.tracks_grad());
        assert!(warm_jvp.tracks_grad());

        let (ng_g, ng_vjp, ng_jvp) = {
            let _guard = ctx.no_grad();
            ctx.with_eager_session(&mut engine, |s| {
                Ok::<_, Error>((
                    s.grad(&y, &x)?,
                    s.vjp(&y, &x, &s_tracked)?,
                    s.jvp(&y, &x, &s_tracked)?,
                ))
            })?
        };
        assert_value_only_derivative(&ctx, &mut engine, &ng_g, &x, &[6.0], "warm-rec grad")?;
        assert_value_only_derivative(&ctx, &mut engine, &ng_vjp, &x, &[54.0], "warm-rec vjp")?;
        assert_value_only_derivative(&ctx, &mut engine, &ng_jvp, &x, &[54.0], "warm-rec jvp")?;
        // Tracked seed itself was never detached.
        assert!(s_tracked.tracks_grad());
    }

    // Order B: warm under `no_grad` first, then call recorded.
    {
        let ctx = EagerRuntime::new()?;
        let mut engine = CpuEngine::serial();
        let x = ctx.variable_from(scalar(3.0))?;
        let y = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;
        let s_tracked = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;

        let (ng_g, ng_vjp, ng_jvp) = {
            let _guard = ctx.no_grad();
            ctx.with_eager_session(&mut engine, |s| {
                Ok::<_, Error>((
                    s.grad(&y, &x)?,
                    s.vjp(&y, &x, &s_tracked)?,
                    s.jvp(&y, &x, &s_tracked)?,
                ))
            })?
        };
        assert_value_only_derivative(&ctx, &mut engine, &ng_g, &x, &[6.0], "warm-ng grad")?;
        assert_value_only_derivative(&ctx, &mut engine, &ng_vjp, &x, &[54.0], "warm-ng vjp")?;
        assert_value_only_derivative(&ctx, &mut engine, &ng_jvp, &x, &[54.0], "warm-ng jvp")?;

        let (rec_g, rec_vjp, rec_jvp) = ctx.with_eager_session(&mut engine, |s| {
            Ok::<_, Error>((
                s.grad(&y, &x)?,
                s.vjp(&y, &x, &s_tracked)?,
                s.jvp(&y, &x, &s_tracked)?,
            ))
        })?;
        assert!(rec_g.tracks_grad());
        assert!(rec_vjp.tracks_grad());
        assert!(rec_jvp.tracks_grad());
        ctx.with_eager_session(&mut engine, |s| {
            assert_eq!(values(&s.grad(&rec_g, &x)?), [2.0]);
            // Independent-seed convention: s_tracked = 9 is treated as an independent seed,
            // so d/dx(2*x*9) = 18.
            assert_eq!(values(&rec_vjp), [54.0]);
            assert_eq!(values(&rec_jvp), [54.0]);
            assert_eq!(values(&s.grad(&rec_vjp, &x)?), [18.0]);
            assert_eq!(values(&s.grad(&rec_jvp, &x)?), [18.0]);
            Ok::<_, Error>(())
        })?;
    }
    Ok(())
}

#[test]
fn recorded_grad_preserves_cross_leaf_dependency() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0))?;
    let z = ctx.variable_from(scalar(5.0))?;
    let cross = ctx.with_eager_session(&mut engine, |s| {
        let xz = s.mul(&x, &z)?;
        let dx = s.grad(&xz, &x)?;
        s.grad(&dx, &z)
    })?;
    assert_eq!(values(&cross), [1.0]);
    Ok(())
}
