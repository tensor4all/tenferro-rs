//! Eager leaf construction must not pay a backend session for host tensors
//! (#1704).

use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

use num_complex::Complex64;

use crate::eager_backend::{cpu_host_owned_read, RecordingEngine};
use crate::{EagerRuntime, Error};
use tenferro_tensor::{DynRank, ErasedHostTensor, Host};
use tenferro_tensor::{
    MemoryKind, Placement, Tensor, TensorRead, TensorStructural, TensorView, TypedTensor,
    TypedTensorView,
};

use super::super::EagerTensor;

fn host_leaf_tensor(salt: f32) -> Result<Tensor, Error> {
    Tensor::from_vec_col_major(
        vec![16, 16],
        (0..16 * 16)
            .map(|index| index as f32 * 0.01 + salt)
            .collect(),
    )
    .map_err(Error::from)
}

fn semantic_leaf_data_ptr(tensor: &EagerTensor) -> *const f32 {
    let retained = tensor
        .semantic
        .as_ref()
        .expect("an eager leaf records its semantic input")
        .leaf_value()
        .expect("a leaf semantic value retains its data");
    retained
        .tensor_read()
        .expect("the retained leaf is readable")
        .as_slice::<f32>()
        .expect("the leaf is f32")
        .as_ptr()
}

fn assert_leaf_keeps_buffer(leaf: &EagerTensor, source: *const f32) -> Result<(), Error> {
    assert_eq!(
        semantic_leaf_data_ptr(leaf),
        source,
        "the semantic leaf must read the imported buffer, not a copy"
    );
    assert_eq!(
        leaf.value()?.as_slice::<f32>()?.as_ptr(),
        source,
        "the concrete value must read the imported buffer"
    );
    Ok(())
}

#[test]
fn runtime_bound_eager_session_reuses_entry_and_rejects_foreign_tensors() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![2.0_f64])?)?;
    let foreign = other.variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;

    let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
        let negated = session.neg(&x)?;
        let restored = session.neg(&negated)?;
        let magnitude = session.abs(&negated)?;
        let exponential = session.exp(&negated)?;
        let conjugate = session.conj(&restored)?;
        assert!(matches!(
            session.neg(&foreign),
            Err(Error::ContextMismatch { .. })
        ));
        Ok::<_, Error>((negated, restored, magnitude, exponential, conjugate))
    })?;
    assert_eq!(y.0.value()?.as_slice::<f64>()?, &[-2.0]);
    assert_eq!(y.1.value()?.as_slice::<f64>()?, &[2.0]);
    assert_eq!(y.2.value()?.as_slice::<f64>()?, &[2.0]);
    assert!((y.3.value()?.as_slice::<f64>()?[0] - (-2.0_f64).exp()).abs() < 1e-12);
    assert_eq!(y.4.value()?.as_slice::<f64>()?, &[2.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.grad(&y.0, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[-1.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.grad(&y.2, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_unary_family_preserves_values_and_ad() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![2.0_f64])?)?;
    let values = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
        let sign = session.sign(&x)?;
        let log = session.log(&x)?;
        let sqrt = session.sqrt(&x)?;
        let rsqrt = session.rsqrt(&x)?;
        let sin = session.sin(&x)?;
        let cos = session.cos(&x)?;
        let tanh = session.tanh(&x)?;
        let expm1 = session.expm1(&x)?;
        let log1p = session.log1p(&x)?;
        let sum = session.add(&sin, &log)?;
        Ok::<_, Error>((sign, sqrt, rsqrt, cos, tanh, expm1, log1p, sum))
    })?;
    let scalar =
        |tensor: &EagerTensor| -> Result<f64, Error> { Ok(tensor.value()?.as_slice::<f64>()?[0]) };
    assert_eq!(scalar(&values.0)?, 1.0);
    for (actual, expected) in [
        (scalar(&values.1)?, 2.0_f64.sqrt()),
        (scalar(&values.2)?, 2.0_f64.sqrt().recip()),
        (scalar(&values.3)?, 2.0_f64.cos()),
        (scalar(&values.4)?, 2.0_f64.tanh()),
        (scalar(&values.5)?, 2.0_f64.exp_m1()),
        (scalar(&values.6)?, 2.0_f64.ln_1p()),
        (
            scalar(
                &ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.grad(&values.7, &x)
                })?,
            )?,
            2.0_f64.cos() + 0.5,
        ),
    ] {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
    Ok(())
}

#[test]
fn runtime_bound_diagonals_preserve_values_ad_and_runtime_identity() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(
        vec![2, 2],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )?)?;
    let foreign = other.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64; 2])?)?;
    let (diagonal, restored, total) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.embed_diag(&foreign, 0, 1),
                Err(Error::ContextMismatch { .. })
            ));
            let diagonal = session.extract_diag(&x, 0, 1)?;
            let restored = session.embed_diag(&diagonal, 0, 1)?;
            let total = session.reduce_sum(&diagonal, None)?;
            Ok::<_, Error>((diagonal, restored, total))
        })?;
    assert_eq!(diagonal.value()?.as_slice::<f64>()?, &[1.0, 4.0]);
    assert_eq!(restored.value()?.as_slice::<f64>()?, &[1.0, 0.0, 0.0, 4.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&total, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0, 0.0, 0.0, 1.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_gather_and_concatenate_preserve_ad_and_identity() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(
        vec![3],
        vec![10.0_f64, 20.0, 30.0],
    )?)?;
    let indices = ctx.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![2_i64, 0])?)?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    let foreign_index =
        other.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![0_i64, 1])?)?;
    let foreign_stack =
        other.constant_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64; 3])?)?;
    let config = tenferro_tensor::GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    };
    let (joined, total) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.concatenate(&[&x, &foreign], 0),
                Err(Error::ContextMismatch { .. })
            ));
            assert!(session.concatenate(&[], 0).is_err());
            assert!(matches!(
                session.gather(&x, &foreign_index, config.clone()),
                Err(Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.stack(&[&x, &foreign_stack], 0),
                Err(Error::ContextMismatch { .. })
            ));
            let selected = session.gather(&x, &indices, config)?;
            let joined = session.concatenate(&[&selected, &selected], 0)?;
            let total = session.reduce_sum(&joined, None)?;
            Ok::<_, Error>((joined, total))
        })?;
    assert_eq!(
        joined.value()?.as_slice::<f64>()?,
        &[30.0, 10.0, 30.0, 10.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&total, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[2.0, 0.0, 2.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_scaling_preserves_errors_and_gradient() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    let integer = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1_i64])?)?;
    let total = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
        assert!(matches!(
            session.scale_real(&foreign, 2.0),
            Err(Error::ContextMismatch { .. })
        ));
        assert!(matches!(
            session.scale_real(&integer, f64::NAN),
            Err(Error::TensorRuntime(
                tenferro_tensor::Error::Validation { .. }
            ))
        ));
        let scaled = session.scale_real(&x, 2.5)?;
        session.reduce_sum(&scaled, None)
    })?;
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&total, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[2.5, 2.5]
    );
    Ok(())
}

#[test]
fn runtime_bound_matmul_preserves_values_ad_and_validation() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let lhs = ctx.variable_from(Tensor::from_vec_col_major(
        vec![2, 2],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )?)?;
    let rhs = ctx.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 6.0])?)?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64; 2])?)?;
    let (product, total) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.matmul(&lhs, &foreign),
                Err(Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.matmul(&rhs, &lhs),
                Err(Error::TensorRuntime(tenferro_tensor::Error::Validation {
                    source: tenferro_tensor::ValidationError::ShapeMismatch { .. },
                    ..
                }))
            ));
            let product = session.matmul(&lhs, &rhs)?;
            let total = session.reduce_sum(&product, None)?;
            Ok::<_, Error>((product, total))
        })?;
    assert_eq!(product.value()?.as_slice::<f64>()?, &[23.0, 34.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&total, &lhs))?
            .value()?
            .as_slice::<f64>()?,
        &[5.0, 5.0, 6.0, 6.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_reductions_preserve_values_ad_and_axis_errors() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(
        vec![3],
        vec![2.0_f64, 3.0, 5.0],
    )?)?;
    let (product, maximum, minimum) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.reduce_prod(&x, Some(&[0, 0])),
                Err(Error::TensorRuntime(tenferro_tensor::Error::Validation {
                    source: tenferro_tensor::ValidationError::DuplicateAxis { .. },
                    ..
                }))
            ));
            Ok::<_, Error>((
                session.reduce_prod(&x, None)?,
                session.reduce_max(&x, None)?,
                session.reduce_min(&x, None)?,
            ))
        })?;
    assert_eq!(product.value()?.as_slice::<f64>()?, &[30.0]);
    assert_eq!(maximum.value()?.as_slice::<f64>()?, &[5.0]);
    assert_eq!(minimum.value()?.as_slice::<f64>()?, &[2.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&product, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[15.0, 10.0, 6.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&maximum, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[0.0, 0.0, 1.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&minimum, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0, 0.0, 0.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_triangles_preserve_values_gradients_and_runtime_identity() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(
        vec![2, 2],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )?)?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?)?;
    let (lower, upper, sum) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.tril(&foreign, 0),
                Err(Error::ContextMismatch { .. })
            ));
            let lower = session.tril(&x, 0)?;
            let upper = session.triu(&x, 0)?;
            let sum = session.reduce_sum(&lower, None)?;
            Ok::<_, Error>((lower, upper, sum))
        })?;
    assert_eq!(lower.value()?.as_slice::<f64>()?, &[1.0, 2.0, 0.0, 4.0]);
    assert_eq!(upper.value()?.as_slice::<f64>()?, &[1.0, 0.0, 3.0, 4.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.grad(&sum, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0, 1.0, 0.0, 1.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_padding_and_reverse_preserve_gradients() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let (reversed, sum) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let padded = session.pad(
                &x,
                tenferro_tensor::PadConfig {
                    edge_padding_low: vec![1],
                    edge_padding_high: vec![1],
                    interior_padding: vec![1],
                },
            )?;
            let reversed = session.reverse(&padded, &[0])?;
            let sum = session.reduce_sum(&reversed, None)?;
            Ok::<_, Error>((reversed, sum))
        })?;
    assert_eq!(
        reversed.value()?.as_slice::<f64>()?,
        &[0.0, 2.0, 0.0, 1.0, 0.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.grad(&sum, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0, 1.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_dynamic_slice_preserves_ad_and_rejects_foreign_indices() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(
        vec![4],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )?)?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![1], vec![1_i64])?)?;
    let (selected, sum) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.dynamic_slice(&x, &foreign, &[2]),
                Err(Error::ContextMismatch { .. })
            ));
            let starts =
                session.constant_from(Tensor::from_vec_col_major(vec![1], vec![1_i64])?)?;
            let selected = session.dynamic_slice(&x, &starts, &[2])?;
            let sum = session.reduce_sum(&selected, None)?;
            Ok::<_, Error>((selected, sum))
        })?;
    assert_eq!(selected.value()?.as_slice::<f64>()?, &[2.0, 3.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.grad(&sum, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[0.0, 1.0, 1.0, 0.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_scatter_preserves_values_ad_and_foreign_checks() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64; 2])?)?;
    let updates = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 7.0])?)?;
    let config = tenferro_tensor::ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    let (result, sum) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let input =
                session.constant_from(Tensor::from_vec_col_major(vec![4], vec![0.0_f64; 4])?)?;
            let indices =
                session.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![1_i64, 3])?)?;
            assert!(matches!(
                session.scatter(&input, &indices, &foreign, config.clone()),
                Err(Error::ContextMismatch { .. })
            ));
            let result = session.scatter(&input, &indices, &updates, config)?;
            let sum = session.reduce_sum(&result, None)?;
            Ok::<_, Error>((result, sum))
        })?;
    assert_eq!(result.value()?.as_slice::<f64>()?, &[0.0, 5.0, 0.0, 7.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&sum, &updates))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0, 1.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_conjugating_dot_preserves_fast_and_tracked_paths() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let lhs = ctx.constant_from(Tensor::from_vec_col_major(
        vec![1, 1],
        vec![Complex64::new(1.0, 2.0)],
    )?)?;
    let rhs = ctx.constant_from(Tensor::from_vec_col_major(
        vec![1, 1],
        vec![Complex64::new(3.0, 4.0)],
    )?)?;
    let tracked = ctx.variable_from(Tensor::from_vec_col_major(
        vec![1, 1],
        vec![Complex64::new(1.0, 2.0)],
    )?)?;
    let config = tenferro_tensor::DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    let (plain, lhs_conj, both, tracked_out) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            Ok::<_, Error>((
                session.dot_general_with(
                    &lhs,
                    &rhs,
                    config.clone(),
                    &tenferro_tensor::DotGeneralOptions::default(),
                )?,
                session.dot_general_with(
                    &lhs,
                    &rhs,
                    config.clone(),
                    &tenferro_tensor::DotGeneralOptions::default().lhs(tenferro_tensor::Conj::Yes),
                )?,
                session.dot_general_with(
                    &lhs,
                    &rhs,
                    config.clone(),
                    &tenferro_tensor::DotGeneralOptions::default()
                        .lhs(tenferro_tensor::Conj::Yes)
                        .rhs(tenferro_tensor::Conj::Yes),
                )?,
                session.dot_general_with(
                    &tracked,
                    &rhs,
                    config.clone(),
                    &tenferro_tensor::DotGeneralOptions::default().lhs(tenferro_tensor::Conj::Yes),
                )?,
            ))
        })?;
    assert_eq!(
        plain.value()?.as_slice::<Complex64>()?,
        &[Complex64::new(-5.0, 10.0)]
    );
    assert_eq!(
        lhs_conj.value()?.as_slice::<Complex64>()?,
        &[Complex64::new(11.0, -2.0)]
    );
    assert_eq!(
        both.value()?.as_slice::<Complex64>()?,
        &[Complex64::new(-5.0, -10.0)]
    );
    assert_eq!(
        tracked_out.value()?.as_slice::<Complex64>()?,
        &[Complex64::new(11.0, -2.0)]
    );
    assert!(tracked_out.tracks_grad());
    Ok(())
}

#[test]
fn runtime_bound_eager_dot_general_preserves_ad_and_validates_dimensions() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    let (lhs, result, loss) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let lhs = session.variable_from(Tensor::from_vec_col_major(
                vec![2, 2],
                vec![1.0_f64, 2.0, 3.0, 4.0],
            )?)?;
            let rhs = session.constant_from(Tensor::from_vec_col_major(
                vec![2, 2],
                vec![5.0_f64, 6.0, 7.0, 8.0],
            )?)?;
            let config = tenferro_tensor::DotGeneralConfig {
                lhs_contracting_dims: [1].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            };
            let result = session.dot_general(&lhs, &rhs, config.clone())?;
            let loss = session.reduce_sum(&result, None)?;
            assert!(matches!(
                session.dot_general(&lhs, &foreign, config),
                Err(Error::ContextMismatch { .. })
            ));
            let invalid = tenferro_tensor::DotGeneralConfig {
                lhs_contracting_dims: [2].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            };
            assert!(matches!(
                session.dot_general(&lhs, &rhs, invalid),
                Err(Error::TensorRuntime(_))
            ));
            Ok::<_, Error>((lhs, result, loss))
        })?;
    assert_eq!(
        result.value()?.as_slice::<f64>()?,
        &[23.0, 34.0, 31.0, 46.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&loss, &lhs))?
            .value()?
            .as_slice::<f64>()?,
        &[12.0, 12.0, 14.0, 14.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_eager_binary_ops_preserve_broadcast_and_vjp() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let scalar = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?)?;

    let (sum, difference, product, loss) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let sum = session.add(&x, &scalar)?;
            let difference = session.sub(&x, &scalar)?;
            let product = session.mul(&x, &scalar)?;
            assert!(matches!(
                session.reduce_sum(&x, Some(&[1])),
                Err(Error::TensorRuntime(_))
            ));
            let loss = session.reduce_sum(&product, None)?;
            Ok::<_, Error>((sum, difference, product, loss))
        })?;
    assert_eq!(loss.value()?.as_slice::<f64>()?, &[9.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&loss, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[3.0, 3.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&loss, &scalar))?
            .value()?
            .as_slice::<f64>()?,
        &[3.0]
    );
    assert_eq!(sum.value()?.as_slice::<f64>()?, &[4.0, 5.0]);
    assert_eq!(difference.value()?.as_slice::<f64>()?, &[-2.0, -1.0]);
    assert_eq!(product.value()?.as_slice::<f64>()?, &[3.0, 6.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .vjp(&sum, &x, &seed))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0, 1.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .vjp(&sum, &scalar, &seed))?
            .value()?
            .as_slice::<f64>()?,
        &[2.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .vjp(&product, &scalar, &seed))?
            .value()?
            .as_slice::<f64>()?,
        &[3.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_binary_family_preserves_broadcast_ad_and_context() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![6.0_f64, 8.0])?)?;
    let scalar = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![2.0_f64])?)?;
    let foreign = other.constant_from(Tensor::from_vec_col_major(vec![], vec![2.0_f64])?)?;
    let (divided, remainder, power, maximum, minimum, loss) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.div(&x, &foreign),
                Err(Error::ContextMismatch { .. })
            ));
            let divided = session.div(&x, &scalar)?;
            let remainder = session.rem(&x, &scalar)?;
            let power = session.pow(&x, &scalar)?;
            let maximum = session.maximum(&x, &scalar)?;
            let minimum = session.minimum(&x, &scalar)?;
            let loss = session.reduce_sum(&divided, None)?;
            Ok::<_, Error>((divided, remainder, power, maximum, minimum, loss))
        })?;
    assert_eq!(divided.value()?.as_slice::<f64>()?, &[3.0, 4.0]);
    assert_eq!(remainder.value()?.as_slice::<f64>()?, &[0.0, 0.0]);
    assert_eq!(power.value()?.as_slice::<f64>()?, &[36.0, 64.0]);
    assert_eq!(maximum.value()?.as_slice::<f64>()?, &[6.0, 8.0]);
    assert_eq!(minimum.value()?.as_slice::<f64>()?, &[2.0, 2.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&loss, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[0.5, 0.5]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&loss, &scalar))?
            .value()?
            .as_slice::<f64>()?,
        &[-3.5]
    );
    Ok(())
}

#[test]
fn runtime_bound_eager_select_and_clamp_preserve_broadcast_ad() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(
        vec![3],
        vec![-2.0_f64, 0.5, 5.0],
    )?)?;
    let (selected, clamped, selected_loss, clamped_loss) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let zero = session.constant_from(Tensor::from_vec_col_major(vec![], vec![0.0_f64])?)?;
            let lo = session.constant_from(Tensor::from_vec_col_major(vec![], vec![-1.0_f64])?)?;
            let hi = session.constant_from(Tensor::from_vec_col_major(vec![], vec![4.0_f64])?)?;
            let positive = session.compare(&x, &zero, tenferro_tensor::CompareDir::Gt)?;
            let selected = session.select(&positive, &x, &zero)?;
            let clamped = session.clamp(&x, &lo, &hi)?;
            let selected_loss = session.reduce_sum(&selected, None)?;
            let clamped_loss = session.reduce_sum(&clamped, None)?;
            Ok::<_, Error>((selected, clamped, selected_loss, clamped_loss))
        })?;
    assert_eq!(selected.value()?.as_slice::<f64>()?, &[0.0, 0.5, 5.0]);
    assert_eq!(clamped.value()?.as_slice::<f64>()?, &[-1.0, 0.5, 4.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&selected_loss, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[0.0, 1.0, 1.0]
    );
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&clamped_loss, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[0.0, 1.0, 0.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_eager_convert_preserves_checked_and_lossy_paths() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let (converted, casted) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let x =
                session.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.2_f64, -2.8])?)?;
            assert!(matches!(
                session.convert(&x, tenferro_tensor::DType::I32),
                Err(Error::TensorRuntime(_))
            ));
            let converted = session.convert(&x, tenferro_tensor::DType::C64)?;
            let casted = session.cast(&x, tenferro_tensor::DType::I32)?;
            Ok::<_, Error>((converted, casted))
        })?;
    assert_eq!(converted.dtype(), tenferro_tensor::DType::C64);
    assert_eq!(casted.value()?.as_slice::<i32>()?, &[1, -2]);
    Ok(())
}

#[test]
fn runtime_bound_eager_transpose_and_slice_preserve_ad_and_ownership() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(
        vec![2, 2],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )?)?;
    let (sliced, copy, loss) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.transpose(&x, &[0, 0]),
                Err(Error::TensorRuntime(_))
            ));
            let transposed = session.transpose(&x, &[1, 0])?;
            let sliced = session.slice(
                &transposed,
                tenferro_tensor::SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![2, 1],
                    strides: vec![1, 1],
                },
            )?;
            let copy = session.duplicate_value(&sliced)?;
            let loss = session.reduce_sum(&sliced, None)?;
            Ok::<_, Error>((sliced, copy, loss))
        })?;
    assert_eq!(sliced.shape(), &[2, 1]);
    assert_eq!(copy.as_slice::<f64>()?, &[1.0, 3.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&loss, &x))?
            .value()?
            .as_slice::<f64>()?,
        &[1.0, 0.0, 1.0, 0.0]
    );
    Ok(())
}

#[test]
fn runtime_bound_captured_views_materialize_untracked_inputs_in_session() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let constant = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let untracked = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
        session.add(&constant, &constant)
    })?;
    assert!(untracked.semantic.is_none());
    let (reshaped, transposed, sliced, broadcast) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let _capture = ctx.capture_trace();
            let reshaped = session.reshape(&untracked, [2, 1])?;
            let transposed = session.transpose(&reshaped, &[1, 0])?;
            let sliced = session.slice(
                &transposed,
                tenferro_tensor::SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![1, 2],
                    strides: vec![1, 1],
                },
            )?;
            let broadcast = session.broadcast_in_dim(&untracked, &[2, 2], &[0])?;
            Ok::<_, Error>((reshaped, transposed, sliced, broadcast))
        })?;
    for (index, value) in [&reshaped, &transposed, &sliced, &broadcast]
        .iter()
        .enumerate()
    {
        assert!(value.semantic.is_some(), "missing trace for view {index}");
    }
    assert_eq!(
        broadcast
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                .duplicate_value(&broadcast))?
            .as_slice::<f64>()?,
        &[2.0, 4.0, 2.0, 4.0]
    );
    Ok(())
}

#[test]
fn borrowed_eager_no_grad_guard_is_scoped_inside_backend_callback() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let variable = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    let output = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
        let _guard = ctx.no_grad();
        session.mul(&variable, &variable)
    })?;
    assert!(!output.tracks_grad());
    assert_eq!(output.value()?.as_slice::<f64>()?, &[4.0]);
    Ok(())
}

#[test]
fn runtime_bound_eager_views_preserve_values_and_validate_before_dispatch() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let other = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let foreign = other.variable_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?)?;

    let (reshaped, broadcast, reshaped_copy, broadcast_copy) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.reshape(&foreign, [1, 2]),
                Err(Error::ContextMismatch { .. })
            ));
            let reshaped = session.reshape(&x, [1, 2])?;
            let broadcast = session.broadcast_in_dim(&x, &[2, 2], &[0])?;
            let reshaped_copy = session.duplicate_value(&reshaped)?;
            let broadcast_copy = session.duplicate_value(&broadcast)?;
            Ok::<_, Error>((reshaped, broadcast, reshaped_copy, broadcast_copy))
        })?;
    assert_eq!(reshaped.shape(), &[1, 2]);
    assert_eq!(broadcast.shape(), &[2, 2]);
    assert_eq!(reshaped_copy.as_slice::<f64>()?, &[1.0, 2.0]);
    assert_eq!(broadcast_copy.as_slice::<f64>()?, &[1.0, 2.0, 1.0, 2.0]);
    Ok(())
}

#[test]
fn host_leaf_construction_needs_no_engine() -> Result<(), Error> {
    let materializations = Arc::new(AtomicUsize::new(0));
    let ctx = EagerRuntime::new()?;

    let native = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])
        .map_err(Error::from)?;
    let leaf = ctx.constant_from(native)?;
    assert_eq!(
        leaf.value()?.as_slice::<f64>().map_err(Error::from)?,
        &[1.0, 2.0, 3.0, 4.0],
        "the engine-free path must materialize the same value"
    );

    // An operation runs on the engine the caller passes in.
    let mut engine = RecordingEngine::new(Arc::clone(&materializations));
    let doubled = ctx.with_eager_session(&mut engine, |s| s.mul(&leaf, &leaf))?;
    assert_eq!(
        doubled.value()?.as_slice::<f64>().map_err(Error::from)?,
        &[1.0, 4.0, 9.0, 16.0]
    );
    Ok(())
}

#[test]
fn owned_leaf_construction_keeps_the_imported_host_buffer() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;

    let tensor = host_leaf_tensor(0.25)?;
    let source = tensor.as_slice::<f32>()?.as_ptr();
    let constant = ctx.constant_from(tensor)?;
    assert_leaf_keeps_buffer(&constant, source)?;

    let tensor = host_leaf_tensor(0.5)?;
    let source = tensor.as_slice::<f32>()?.as_ptr();
    let variable = ctx.variable_from(tensor)?;
    assert_leaf_keeps_buffer(&variable, source)?;

    let tensor = host_leaf_tensor(0.75)?;
    let source = tensor.as_slice::<f32>()?.as_ptr();
    let session_constant = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        s.constant_from(tensor)
    })?;
    assert_leaf_keeps_buffer(&session_constant, source)?;

    let tensor = host_leaf_tensor(1.0)?;
    let source = tensor.as_slice::<f32>()?.as_ptr();
    let session_variable = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        s.variable_from(tensor)
    })?;
    assert_leaf_keeps_buffer(&session_variable, source)?;

    Ok(())
}

#[test]
fn gradient_slots_accumulate_on_borrowed_cpu_session() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let left = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    let right = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    for expected in [[3.0, 4.0], [6.0, 8.0]] {
        let cotangents = HashMap::from([
            (
                left.key.clone(),
                Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?,
            ),
            (
                right.key.clone(),
                Tensor::from_vec_col_major(vec![1], vec![4.0_f64])?,
            ),
        ]);

        ctx.store_grads(cotangents, &mut tenferro_cpu::CpuEngine::serial())?;
        assert_eq!(
            left.grad()?
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())?
                .as_slice::<f64>()?,
            &[expected[0]]
        );
        assert_eq!(
            right
                .grad()?
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())?
                .as_slice::<f64>()?,
            &[expected[1]]
        );
    }
    Ok(())
}

/// The eager fast path must accept and decline exactly what the CPU backend's
/// session path does, so leaf construction cannot diverge from the backend.
#[test]
fn host_leaf_materialization_matches_the_cpu_backend_acceptance() -> Result<(), Error> {
    let host = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])
        .map_err(Error::from)?;

    // Accepted: an owned host tensor with a preset scalar, with the same bytes
    // the CPU backend's own entry produces.
    let fast = cpu_host_owned_read(&TensorRead::from_tensor(&host))
        .expect("an owned host tensor has a session-free path")
        .map_err(Error::from)?;
    let mut cpu = tenferro_cpu::CpuEngine::serial();
    let session = cpu
        .to_contiguous_read(TensorRead::from_tensor(&host))
        .map_err(Error::from)?;
    assert_eq!(
        fast.as_slice::<f64>().map_err(Error::from)?,
        session.as_slice::<f64>().map_err(Error::from)?
    );

    // Declined: a view read keeps the session path.
    let data = [1.0_f64, 2.0, 3.0, 4.0];
    let view = TensorView::F64(
        TypedTensorView::from_col_major(&[2, 2], &data)
            .map_err(Error::from)?
            .transpose_view([1, 0])
            .map_err(Error::from)?,
    );
    assert!(cpu_host_owned_read(&TensorRead::from_view(view)).is_none());

    // Declined: device memory is refused by the CPU backend, so the eager path
    // must decline and let the session report that typed error. The payload is a
    // backend buffer rather than a host tensor with a device label, because a
    // host payload is host memory whatever the label says.
    let placed = Tensor::from_typed::<f64>(
        TypedTensor::<f64>::from_buffer_col_major(
            vec![1],
            tenferro_tensor::StorageBuffer::Backend(Box::new(
                tenferro_tensor::BackendStorageHandle::<f64>::new_with_len(51, 1),
            )),
            Placement {
                memory_kind: MemoryKind::Device,
                device: None,
                cpu_affinity: None,
            },
        )
        .map_err(Error::from)?,
    );
    assert!(cpu_host_owned_read(&TensorRead::from_tensor(&placed)).is_none());
    assert!(tenferro_cpu::CpuEngine::serial()
        .to_contiguous_read(TensorRead::from_tensor(&placed))
        .is_err());

    // Declined: a caller-owned external scalar keeps the session path.
    let payload =
        TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![7.0_f64])
            .expect("valid host tensor");
    let external = Tensor::external(ErasedHostTensor::new(payload));
    assert!(cpu_host_owned_read(&TensorRead::from_tensor(&external)).is_none());
    Ok(())
}

#[test]
fn calling_thread_no_grad_governs_a_session_callback() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;

    // Whichever thread the managed executor picks, the outer guard governs it.
    let y = {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.neg(&x))?
    };
    assert!(
        !y.tracks_grad(),
        "the outer no_grad must reach the callback"
    );

    // The worker's counters are restored: without the guard, recording resumes
    // for a callback that may land on the same worker.
    let z = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.neg(&x))?;
    assert!(z.tracks_grad());
    Ok(())
}

#[test]
fn a_guard_started_inside_the_callback_stays_local_to_it() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?)?;
    let (untracked, tracked) =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let untracked = {
                let _guard = ctx.no_grad();
                s.neg(&x)?
            };
            Ok::<_, Error>((untracked, s.neg(&x)?))
        })?;
    assert!(!untracked.tracks_grad());
    assert!(tracked.tracks_grad());
    // Nothing leaked back to the calling thread.
    let after = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.neg(&x))?;
    assert!(after.tracks_grad());
    Ok(())
}

#[test]
fn calling_thread_capture_trace_governs_a_session_callback() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let y = {
        let _capture = ctx.capture_trace();
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))?
    };
    let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?)?;
    // Differentiating with respect to the untracked leaf needs the semantic
    // trace that only the outer capture guard makes the callback record.
    let dx = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        s.vjp(&y, &x, &seed)
    })?;
    assert_eq!(dx.value()?.as_slice::<f64>()?, &[2.0, 4.0]);
    Ok(())
}

#[test]
fn into_value_hands_a_unique_leaf_the_buffer_it_retained() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let tensor = host_leaf_tensor(0.125)?;
    let source = tensor.as_slice::<f32>()?.as_ptr();
    let leaf = ctx.constant_from(tensor)?;
    assert_leaf_keeps_buffer(&leaf, source)?;

    // A unique leaf has no other handle on its retained allocation, so
    // extraction returns that allocation instead of copying its values.
    let extracted = match leaf.into_value() {
        Ok(extracted) => extracted,
        Err(_) => panic!("a uniquely owned leaf must hand its retained tensor back"),
    };
    assert_eq!(extracted.shape(), &[16, 16]);
    assert_eq!(
        extracted.as_slice::<f32>()?.as_ptr(),
        source,
        "the extracted tensor must be the retained buffer, not a copy"
    );
    Ok(())
}

#[test]
fn into_value_refuses_a_leaf_a_recorded_op_still_holds() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    let key = x.key.clone();
    let trace = x.trace.clone();
    let ctx_id = x.ctx_id();
    let grad_slot = Arc::clone(x.grad_slot.as_ref().unwrap());

    // The recorded operation keeps the leaf's semantic handle, and with it the
    // retained allocation, alive: extraction must refuse rather than copy.
    let loss = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        let squared = s.mul(&x, &x)?;
        s.reduce_sum(&squared, Some(&[0]))
    })?;
    // Hold `loss` across the refusal: dropping it would release the recorded
    // operation and with it the leaf's shared retained allocation.
    assert_eq!(loss.value()?.as_slice::<f64>()?, &[13.0]);

    let handle = match x.into_value() {
        Ok(_) => panic!("a leaf a recorded op still holds must not hand its buffer over"),
        Err(crate::IntoValueError::NotUnique(handle)) => handle,
        Err(crate::IntoValueError::Extract { .. }) => {
            panic!("a shared retained allocation refuses with NotUnique, not Extract")
        }
    };
    assert_eq!(handle.key, key, "the refused handle keeps its value key");
    assert_eq!(
        handle.trace.is_some(),
        trace.is_some(),
        "the refused handle keeps its trace"
    );
    assert_eq!(
        handle.ctx_id(),
        ctx_id,
        "the refused handle keeps its context"
    );
    assert!(
        Arc::ptr_eq(handle.grad_slot.as_ref().unwrap(), &grad_slot),
        "the refused handle keeps its gradient slot"
    );

    // The refused handle is still a working leaf: it reads its value, records
    // new operations, and differentiation through them uses the gradient slot
    // the rebuilt handle kept.
    assert_eq!(handle.value()?.as_slice::<f64>()?, &[2.0, 3.0]);
    let gradient =
        handle
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                let squared = s.mul(&handle, &handle)?;
                let loss = s.reduce_sum(&squared, None)?;
                s.grad(&loss, &handle)
            })?;
    assert_eq!(gradient.value()?.as_slice::<f64>()?, &[4.0, 6.0]);
    Ok(())
}

#[test]
fn backward_from_a_pre_refusal_loss_reaches_the_rebuilt_leaf() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    let loss = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        let squared = s.mul(&x, &x)?;
        s.reduce_sum(&squared, Some(&[0]))
    })?;

    // The recorded loss keeps the leaf shared, so `into_value` refuses and
    // rebuilds the handle; the original record is dropped by the refusal.
    let handle = match x.into_value() {
        Ok(_) => panic!("a leaf a recorded op still holds must not hand its buffer over"),
        Err(crate::IntoValueError::NotUnique(handle)) => handle,
        Err(crate::IntoValueError::Extract { .. }) => panic!("expected NotUnique"),
    };

    // `backward` from the loss recorded before the refusal still resolves the
    // leaf through the runtime's value records and writes its gradient.
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })?;
    let gradient = handle
        .grad()?
        .expect("backward must write the rebuilt leaf's gradient");
    assert_eq!(gradient.as_slice::<f64>()?, &[4.0, 6.0]);
    Ok(())
}

#[test]
fn into_value_refuses_a_view_layout_instead_of_changing_values() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.constant_from(Tensor::from_vec_col_major(
        vec![2, 2],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )?)?;
    let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        s.transpose(&x, &[1, 0])
    })?;
    let handle = match y.into_value() {
        Ok(tensor) => panic!("extracted {:?}", tensor.as_slice::<f64>()),
        Err(crate::IntoValueError::Extract { value, .. }) => value,
        Err(crate::IntoValueError::NotUnique(_)) => panic!("the handle is unique"),
    };
    // The handle comes back unchanged and still reads the transposed values;
    // an explicit duplicate is the compact copy.
    let copy = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        s.duplicate_value(&handle)
    })?;
    assert_eq!(copy.as_slice::<f64>()?, &[1.0, 3.0, 2.0, 4.0]);
    Ok(())
}

#[test]
fn no_grad_guard_tracks_before_inside_and_after_its_scope() -> Result<(), Error> {
    let ctx = EagerRuntime::new()?;
    let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    let before =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))?;
    assert!(before.tracks_grad());
    let inside = {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))?
    };
    assert!(!inside.tracks_grad());
    assert_eq!(inside.value()?.as_slice::<f64>()?, &[4.0]);
    let after =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))?;
    assert!(after.tracks_grad());
    Ok(())
}

#[test]
fn guard_flags_restore_the_prior_depth_on_scope_exit_and_early_error() -> Result<(), Error> {
    #[derive(Debug)]
    struct Stop;
    impl From<Error> for Stop {
        fn from(_: Error) -> Self {
            Stop
        }
    }

    let ctx = EagerRuntime::new()?;
    assert!(super::super::eager_grad_recording_enabled());
    assert!(!super::super::eager_capture_active());

    // Nested guard: dropping the inner guard restores the outer depth, not zero.
    {
        let _outer = ctx.no_grad();
        assert!(!super::super::eager_grad_recording_enabled());
        {
            let _inner = ctx.no_grad();
            assert!(!super::super::eager_grad_recording_enabled());
        }
        assert!(!super::super::eager_grad_recording_enabled());
    }
    assert!(super::super::eager_grad_recording_enabled());

    {
        let _outer = ctx.capture_trace();
        assert!(super::super::eager_capture_active());
        {
            let _inner = ctx.capture_trace();
            assert!(super::super::eager_capture_active());
        }
        assert!(super::super::eager_capture_active());
    }
    assert!(!super::super::eager_capture_active());

    // Early Err return drops the guard and restores the prior depth.
    let stopped: Result<(), Stop> =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |_s| {
            let _guard = ctx.no_grad();
            assert!(!super::super::eager_grad_recording_enabled());
            Err(Stop)
        });
    assert!(stopped.is_err());
    assert!(super::super::eager_grad_recording_enabled());

    let stopped: Result<(), Stop> =
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |_s| {
            let _capture = ctx.capture_trace();
            assert!(super::super::eager_capture_active());
            Err(Stop)
        });
    assert!(stopped.is_err());
    assert!(!super::super::eager_capture_active());

    // An early Err inside a nested scope restores the outer guard's depth.
    {
        let _outer = ctx.no_grad();
        let stopped: Result<(), Stop> =
            ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |_s| {
                let _inner = ctx.no_grad();
                assert!(!super::super::eager_grad_recording_enabled());
                return Err(Stop);
            });
        assert!(stopped.is_err());
        assert!(!super::super::eager_grad_recording_enabled());
    }
    assert!(super::super::eager_grad_recording_enabled());
    Ok(())
}
