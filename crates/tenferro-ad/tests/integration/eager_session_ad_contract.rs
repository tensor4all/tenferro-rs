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

/// Scalar fixture from #3235: `x = 3`, `y = x*x`, `v = 2`, plus `dy = grad(y, x)`
/// recorded before any `no_grad` guard. `dy` is built on its own runtime and
/// engine so constructing it never pre-warms the caches of `ctx`.
struct NoGradFixture {
    x: EagerTensor,
    v: EagerTensor,
    y: EagerTensor,
    dy_ctx: Arc<EagerRuntime>,
    dy_x: EagerTensor,
    dy_v: EagerTensor,
    dy: EagerTensor,
}

fn no_grad_fixture(
    ctx: &Arc<EagerRuntime>,
    engine: &mut CpuEngine,
) -> Result<NoGradFixture, Error> {
    let x = ctx.variable_from(scalar(3.0))?;
    let v = ctx.constant_from(scalar(2.0))?;
    let y = ctx.with_eager_session(engine, |s| s.mul(&x, &x))?;
    let dy_ctx = EagerRuntime::new()?;
    let mut dy_engine = CpuEngine::serial();
    let dy_x = dy_ctx.variable_from(scalar(3.0))?;
    let dy_v = dy_ctx.constant_from(scalar(2.0))?;
    let dy = dy_ctx.with_eager_session(&mut dy_engine, |s| {
        let dy_y = s.mul(&dy_x, &dy_x)?;
        s.grad(&dy_y, &dy_x)
    })?;
    Ok(NoGradFixture {
        x,
        v,
        y,
        dy_ctx,
        dy_x,
        dy_v,
        dy,
    })
}

struct TableRow {
    label: &'static str,
    result: EagerTensor,
    expected: f64,
    ctx: Arc<EagerRuntime>,
    wrt: EagerTensor,
}

/// The five rows of the #3235 table in strict and optional form, evaluated in
/// the calling thread's current recording mode.
fn five_row_table(
    ctx: &Arc<EagerRuntime>,
    engine: &mut CpuEngine,
    f: &NoGradFixture,
) -> Result<Vec<TableRow>, Error> {
    let present = |r: Option<EagerTensor>, label: &str| -> Result<EagerTensor, Error> {
        Ok(r.unwrap_or_else(|| panic!("{label}: optional form returned None")))
    };
    let (g, g_opt, vjp, vjp_opt, jvp, jvp_opt, id, id_opt) =
        ctx.with_eager_session(engine, |s| {
            Ok::<_, Error>((
                s.grad(&f.y, &f.x)?,
                present(s.grad_optional(&f.y, &f.x)?, "grad_optional")?,
                s.vjp(&f.y, &f.x, &f.v)?,
                present(s.vjp_optional(&f.y, &f.x, &f.v)?, "vjp_optional")?,
                s.jvp(&f.y, &f.x, &f.v)?,
                present(s.jvp_optional(&f.y, &f.x, &f.v)?, "jvp_optional")?,
                s.jvp(&f.x, &f.x, &f.v)?,
                present(s.jvp_optional(&f.x, &f.x, &f.v)?, "jvp_optional(x)")?,
            ))
        })?;
    let (jvp_dy, jvp_dy_opt) = f.dy_ctx.with_eager_session(engine, |s| {
        Ok::<_, Error>((
            s.jvp(&f.dy, &f.dy_x, &f.dy_v)?,
            present(s.jvp_optional(&f.dy, &f.dy_x, &f.dy_v)?, "jvp_optional(dy)")?,
        ))
    })?;
    let row = |label, result, expected, row_ctx: &Arc<EagerRuntime>, wrt: &EagerTensor| TableRow {
        label,
        result,
        expected,
        ctx: Arc::clone(row_ctx),
        wrt: wrt.clone(),
    };
    Ok(vec![
        row("grad(y,x)", g, 6.0, ctx, &f.x),
        row("grad_optional(y,x)", g_opt, 6.0, ctx, &f.x),
        row("vjp(y,x,v)", vjp, 12.0, ctx, &f.x),
        row("vjp_optional(y,x,v)", vjp_opt, 12.0, ctx, &f.x),
        row("jvp(y,x,v)", jvp, 12.0, ctx, &f.x),
        row("jvp_optional(y,x,v)", jvp_opt, 12.0, ctx, &f.x),
        row("jvp(dy,x,v)", jvp_dy, 4.0, &f.dy_ctx, &f.dy_x),
        row("jvp_optional(dy,x,v)", jvp_dy_opt, 4.0, &f.dy_ctx, &f.dy_x),
        row("jvp(x,x,v)", id, 2.0, ctx, &f.x),
        row("jvp_optional(x,x,v)", id_opt, 2.0, ctx, &f.x),
    ])
}

/// Every row of `table` is value-only and disconnected from its `wrt` after exit.
fn assert_table_value_only(
    engine: &mut CpuEngine,
    table: &[TableRow],
    context: &str,
) -> TestResult {
    for row in table {
        let label = format!("{context}: {}", row.label);
        assert_value_only_derivative(
            &row.ctx,
            engine,
            &row.result,
            &row.wrt,
            &[row.expected],
            &label,
        )?;
    }
    Ok(())
}

/// Every row of `table` has its expected value, and the six rows that depend
/// on `x` (`grad`, `vjp`, `jvp` of `y`, strict and optional: 2x, 2xv, 2xv)
/// record outside `no_grad`. `jvp(dy,x,v)` and `jvp(x,x,v)` are constant in
/// `x`, so their recording is not asserted here.
fn assert_table_recorded(table: &[TableRow], context: &str) {
    for row in table {
        assert_eq!(
            values(&row.result),
            [row.expected],
            "{context}: {}: value",
            row.label
        );
    }
    for row in &table[..6] {
        assert!(
            row.result.tracks_grad(),
            "{context}: {}: must record outside no_grad",
            row.label
        );
    }
}

/// Both cache-warming orders run the full five-row table in strict and
/// optional form: warming the recorded route first must not leak recording
/// into a guarded call, and warming the guarded route first must not make a
/// later recorded call value-only.
#[test]
fn no_grad_five_row_table_holds_in_both_cache_warming_orders() -> TestResult {
    // Order A: recorded first, then guarded.
    {
        let ctx = EagerRuntime::new()?;
        let mut engine = CpuEngine::serial();
        let f = no_grad_fixture(&ctx, &mut engine)?;
        let warm = five_row_table(&ctx, &mut engine, &f)?;
        assert_table_recorded(&warm, "order A warm (recorded)");
        let guarded = {
            let _guard = ctx.no_grad();
            five_row_table(&ctx, &mut engine, &f)?
        };
        assert_table_value_only(&mut engine, &guarded, "order A guarded")?;
        // The recorded warm-up results keep their history after the guarded pass.
        ctx.with_eager_session(&mut engine, |s| {
            assert_eq!(values(&s.grad(&warm[0].result, &f.x)?), [2.0]);
            assert_eq!(values(&s.grad(&warm[1].result, &f.x)?), [2.0]);
            Ok::<_, Error>(())
        })?;
        assert_eq!(
            grad_of(&f.x),
            None,
            "functional calls leave leaf slots empty"
        );
        assert_eq!(
            grad_of(&f.dy_x),
            None,
            "functional calls leave leaf slots empty"
        );
    }
    // Order B: guarded first, then recorded.
    {
        let ctx = EagerRuntime::new()?;
        let mut engine = CpuEngine::serial();
        let f = no_grad_fixture(&ctx, &mut engine)?;
        let cold = ctx.cache_stats()?;
        assert_eq!(
            cold.ad_transforms.entries, 0,
            "order B: ad_transforms must start cold before the guarded pass"
        );
        assert_eq!(
            cold.prepared_derivatives.entries, 0,
            "order B: prepared_derivatives must start cold before the guarded pass"
        );
        assert_eq!(
            cold.variant_fragments.entries, 0,
            "order B: variant_fragments must start cold before the guarded pass"
        );
        let guarded = {
            let _guard = ctx.no_grad();
            five_row_table(&ctx, &mut engine, &f)?
        };
        assert!(
            ctx.cache_stats()?.variant_fragments.entries > 0,
            "order B: guarded pass must warm the shared reverse cache"
        );
        assert_table_value_only(&mut engine, &guarded, "order B guarded")?;
        let recorded = five_row_table(&ctx, &mut engine, &f)?;
        assert_table_recorded(&recorded, "order B recorded");
        ctx.with_eager_session(&mut engine, |s| {
            // A fresh recorded `grad(y,x)` and the pre-guard `dy` both give 2.
            assert_eq!(values(&s.grad(&recorded[0].result, &f.x)?), [2.0]);
            assert_eq!(values(&s.grad(&recorded[1].result, &f.x)?), [2.0]);
            Ok::<_, Error>(())
        })?;
        f.dy_ctx.with_eager_session(&mut engine, |s| {
            assert_eq!(values(&s.grad(&f.dy, &f.dy_x)?), [2.0]);
            Ok::<_, Error>(())
        })?;
        assert_eq!(
            grad_of(&f.x),
            None,
            "functional calls leave leaf slots empty"
        );
        assert_eq!(
            grad_of(&f.dy_x),
            None,
            "functional calls leave leaf slots empty"
        );
    }
    Ok(())
}

/// Nested guards: the table stays value-only under the inner guard, under the
/// outer guard after the inner one drops, and under a `capture_trace()` nested
/// inside or outside either guard; recording comes back only after the
/// outermost guard drops.
#[test]
fn nested_no_grad_guards_keep_strict_and_optional_forms_value_only() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let f = no_grad_fixture(&ctx, &mut engine)?;

    let outer = ctx.no_grad();
    let (inner_table, inner_capture_table) = {
        let _inner = ctx.no_grad();
        let inner_table = five_row_table(&ctx, &mut engine, &f)?;
        let _capture = ctx.capture_trace();
        let inner_capture_table = five_row_table(&ctx, &mut engine, &f)?;
        (inner_table, inner_capture_table)
    };
    let after_inner = five_row_table(&ctx, &mut engine, &f)?;
    drop(outer);

    assert_table_value_only(&mut engine, &inner_table, "inner guard")?;
    assert_table_value_only(
        &mut engine,
        &inner_capture_table,
        "inner guard + capture_trace",
    )?;
    assert_table_value_only(&mut engine, &after_inner, "outer guard after inner drop")?;

    let capture_outer_table = {
        let _capture = ctx.capture_trace();
        let _outer = ctx.no_grad();
        let _inner = ctx.no_grad();
        five_row_table(&ctx, &mut engine, &f)?
    };
    assert_table_value_only(
        &mut engine,
        &capture_outer_table,
        "capture_trace around nested guards",
    )?;

    let restored = five_row_table(&ctx, &mut engine, &f)?;
    assert_table_recorded(&restored, "after outermost guard");
    ctx.with_eager_session(&mut engine, |s| {
        assert_eq!(values(&s.grad(&restored[0].result, &f.x)?), [2.0]);
        Ok::<_, Error>(())
    })?;
    Ok(())
}

/// An early error return from inside nested guards (strict and optional
/// forms) restores the previous recording mode once the outermost guard drops.
#[test]
fn no_grad_early_error_in_nested_guards_restores_recording() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let f = no_grad_fixture(&ctx, &mut engine)?;
    let wrong_seed = ctx.constant_from(vector(&[1.0, 2.0]))?;

    fn failing(
        ctx: &Arc<EagerRuntime>,
        engine: &mut CpuEngine,
        f: &NoGradFixture,
        wrong_seed: &EagerTensor,
        optional: bool,
    ) -> Result<Option<EagerTensor>, Error> {
        let _outer = ctx.no_grad();
        let _inner = ctx.no_grad();
        ctx.with_eager_session(engine, |s| {
            if optional {
                s.jvp_optional(&f.y, &f.x, wrong_seed)
            } else {
                s.jvp(&f.y, &f.x, wrong_seed).map(Some)
            }
        })
    }
    assert!(failing(&ctx, &mut engine, &f, &wrong_seed, false).is_err());
    let after_strict = ctx.with_eager_session(&mut engine, |s| s.jvp(&f.y, &f.x, &f.v))?;
    assert!(
        after_strict.tracks_grad(),
        "recording restored after strict error"
    );
    assert!(failing(&ctx, &mut engine, &f, &wrong_seed, true).is_err());
    let after_optional = ctx.with_eager_session(&mut engine, |s| s.grad(&f.y, &f.x))?;
    assert!(
        after_optional.tracks_grad(),
        "recording restored after optional error"
    );
    ctx.with_eager_session(&mut engine, |s| {
        assert_eq!(values(&s.grad(&after_optional, &f.x)?), [2.0]);
        Ok::<_, Error>(())
    })?;
    Ok(())
}

/// With an initially empty slot, `backward(y)` then `backward_with(y, v)`
/// inside `no_grad` accumulate 6 then 18; guarded functional calls on the same
/// graph do not touch the slot.
#[test]
fn no_grad_backward_accumulates_from_an_empty_slot() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0))?;
    let v = ctx.constant_from(scalar(2.0))?;
    let y = ctx.with_eager_session(&mut engine, |s| s.mul(&x, &x))?;
    assert_eq!(grad_of(&x), None, "slot starts empty");
    {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| {
            let g = s.grad(&y, &x)?;
            let opt = s.vjp_optional(&y, &x, &v)?;
            assert!(!g.tracks_grad());
            assert!(opt.is_some_and(|t| !t.tracks_grad()));
            assert_eq!(grad_of(&x), None, "functional calls leave the slot empty");
            s.backward(&y)?;
            assert_eq!(grad_of(&x), Some(vec![6.0]));
            s.backward_with(&y, &v)?;
            assert_eq!(grad_of(&x), Some(vec![18.0]));
            Ok::<_, Error>(())
        })?;
    }
    assert_eq!(
        grad_of(&x),
        Some(vec![18.0]),
        "slot kept after the guard drops"
    );
    Ok(())
}

/// The guard is read from the calling thread at the derivative call: a guard
/// taken before a session callback applies inside it, a guard taken inside a
/// callback ends with its scope, and a guard held on another thread does not
/// suppress recording on this one (nor the reverse).
#[test]
fn no_grad_scope_is_the_calling_thread_across_session_callbacks() -> TestResult {
    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let f = no_grad_fixture(&ctx, &mut engine)?;

    // Guard taken outside the callback applies to calls inside it.
    let outside = {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| s.grad(&f.y, &f.x))?
    };
    assert_value_only_derivative(
        &ctx,
        &mut engine,
        &outside,
        &f.x,
        &[6.0],
        "guard outside callback",
    )?;

    // Guard taken inside the callback covers only its own scope.
    let (inside, after_inner_scope) = ctx.with_eager_session(&mut engine, |s| {
        let inside = {
            let _guard = ctx.no_grad();
            s.vjp(&f.y, &f.x, &f.v)?
        };
        Ok::<_, Error>((inside, s.vjp(&f.y, &f.x, &f.v)?))
    })?;
    assert_value_only_derivative(
        &ctx,
        &mut engine,
        &inside,
        &f.x,
        &[12.0],
        "guard inside callback",
    )?;
    assert!(
        after_inner_scope.tracks_grad(),
        "recording restored inside the callback"
    );

    // A guard on another thread does not affect this thread, and this thread's
    // guard does not affect the other one. Use one-shot channels (rather than a
    // cyclic barrier) and defer all assertions until after `join` so any error
    // or panic drops its sender and releases the peer cleanly instead of
    // deadlocking `thread::scope`.
    let (while_other_guarded, mine, other_guarded, other_recorded) = std::thread::scope(
        |scope| -> Result<(bool, bool, bool, bool), Box<dyn std::error::Error>> {
            let (other_guarded_tx, other_guarded_rx) = std::sync::mpsc::channel::<()>();
            let (main_recorded_tx, main_recorded_rx) = std::sync::mpsc::channel::<()>();
            let (main_guarded_tx, main_guarded_rx) = std::sync::mpsc::channel::<()>();
            let (other_recorded_tx, other_recorded_rx) = std::sync::mpsc::channel::<()>();
            let other_ctx = Arc::clone(&ctx);

            let other = scope.spawn(move || -> Result<(bool, bool), String> {
                let mut engine = CpuEngine::serial();
                let x = other_ctx
                    .variable_from(scalar(3.0))
                    .map_err(|e| e.to_string())?;
                let y = other_ctx
                    .with_eager_session(&mut engine, |s| s.mul(&x, &x))
                    .map_err(|e| e.to_string())?;
                let guarded = {
                    let _guard = other_ctx.no_grad();
                    let _ = other_guarded_tx.send(()); // main thread records while this guard is held
                    main_recorded_rx.recv().map_err(|_| {
                        "main thread exited before releasing worker guard".to_string()
                    })?;
                    other_ctx
                        .with_eager_session(&mut engine, |s| s.grad(&y, &x))
                        .map_err(|e| e.to_string())?
                };
                main_guarded_rx
                    .recv()
                    .map_err(|_| "main thread exited before acquiring its guard".to_string())?; // main thread holds its guard now
                let recorded = other_ctx
                    .with_eager_session(&mut engine, |s| s.grad(&y, &x))
                    .map_err(|e| e.to_string())?;
                let _ = other_recorded_tx.send(());
                Ok((guarded.tracks_grad(), recorded.tracks_grad()))
            });

            if other_guarded_rx.recv().is_err() {
                drop((main_recorded_tx, main_guarded_tx));
                other.join().expect("thread")?;
                return Err("worker exited before acquiring its guard".into());
            }
            let while_other_guarded =
                ctx.with_eager_session(&mut engine, |s| s.grad(&f.y, &f.x))?;
            let _ = main_recorded_tx.send(());
            let mine = {
                let _guard = ctx.no_grad();
                let _ = main_guarded_tx.send(());
                let mine = ctx.with_eager_session(&mut engine, |s| s.grad(&f.y, &f.x))?;
                let _ = other_recorded_rx.recv();
                mine
            };
            let (other_guarded, other_recorded) = other.join().expect("thread")?;
            Ok((
                while_other_guarded.tracks_grad(),
                mine.tracks_grad(),
                other_guarded,
                other_recorded,
            ))
        },
    )?;
    assert!(
        while_other_guarded,
        "another thread's guard must not suppress this thread's recording"
    );
    assert!(!mine, "this thread's own guard applies");
    assert!(!other_guarded, "other thread: its own guard applies");
    assert!(
        other_recorded,
        "other thread: this thread's guard must not apply"
    );
    Ok(())
}
