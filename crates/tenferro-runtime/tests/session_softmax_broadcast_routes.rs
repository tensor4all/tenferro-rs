//! #2143 item 1 and #3138: session composites must broadcast as metadata views
//! rather than materializing, and CPU `softmax`/`masked_softmax` on any axis
//! must route directly through the fused `SoftmaxRow` kernel, and CPU
//! `layer_norm` through the fused `NormRow` kernel, with zero composite
//! broadcasts. The view-only property of the remaining composite broadcasts is
//! covered by the `composite::session` unit tests.

use tenferro_cpu::{cpu_norm_row_kernel_count, cpu_softmax_row_kernel_count, CpuEngine};
use tenferro_runtime::composite::{set_broadcast_route_observation, take_broadcast_routes};
use tenferro_runtime::{CoreOps, TypedTensor};
use tenferro_tensor::Dest;

#[test]
fn the_session_softmax_and_layer_norm_use_fused_kernels_without_broadcasts(
) -> tenferro_runtime::Result<()> {
    let x = TypedTensor::<f32>::from_vec_col_major(
        vec![2, 4, 2],
        (0..16).map(|index| index as f32 * 0.5 - 3.0).collect(),
    )?;
    // A right-aligned mask broadcast across inner and axis dimensions.
    let mask = TypedTensor::<bool>::from_vec_col_major(vec![1, 2], vec![true, false])?;
    let mut engine = CpuEngine::serial();

    set_broadcast_route_observation(true);
    let before = cpu_softmax_row_kernel_count();
    let y = x.softmax(1, &mut engine)?;
    let softmax_routes = take_broadcast_routes();
    let masked = x.masked_softmax(&mask, 1, &mut engine)?;
    let masked_routes = take_broadcast_routes();
    let after = cpu_softmax_row_kernel_count();
    let norm_before = cpu_norm_row_kernel_count();
    let normed = x.layer_norm(1, None, None, 1e-5, &mut engine)?;
    let norm_routes = take_broadcast_routes();
    let norm_after = cpu_norm_row_kernel_count();
    set_broadcast_route_observation(false);

    assert_eq!(y.shape(), &[2, 4, 2]);
    assert_eq!(masked.shape(), &[2, 4, 2]);
    assert_eq!(normed.shape(), &[2, 4, 2]);
    assert_eq!(
        after - before,
        2,
        "CPU softmax and masked_softmax on axis 1 must reach SoftmaxRow"
    );
    assert!(
        softmax_routes.is_empty(),
        "fused CPU softmax must not emit composite broadcasts, got {softmax_routes:?}"
    );
    assert!(
        masked_routes.is_empty(),
        "fused CPU masked_softmax must not emit composite broadcasts, got {masked_routes:?}"
    );
    assert_eq!(
        norm_after - norm_before,
        1,
        "CPU layer_norm on axis 1 must reach NormRow"
    );
    assert!(
        norm_routes.is_empty(),
        "fused CPU layer_norm must not emit composite broadcasts, got {norm_routes:?}"
    );
    Ok(())
}

#[test]
fn overwrite_destinations_reuse_the_fused_kernels_without_broadcasts(
) -> tenferro_runtime::Result<()> {
    let x = TypedTensor::<f32>::from_vec_col_major(
        vec![2, 4, 2],
        (0..16).map(|index| index as f32 * 0.5 - 3.0).collect(),
    )?;
    let mask = TypedTensor::<bool>::from_vec_col_major(vec![1, 2], vec![true, false])?;
    let weight = TypedTensor::<f32>::from_vec_col_major(vec![4], vec![1.0, 0.5, 1.5, 2.0])?;
    let bias = TypedTensor::<f32>::from_vec_col_major(vec![4], vec![0.1, -0.2, 0.3, -0.4])?;
    let mut out = TypedTensor::<f32>::from_vec_col_major(vec![2, 4, 2], vec![f32::NAN; 16])?;
    let mut engine = CpuEngine::serial();

    set_broadcast_route_observation(true);
    let before = cpu_softmax_row_kernel_count();
    x.softmax_into(1, &mut engine, Dest::overwrite(&mut out))?;
    let softmax_routes = take_broadcast_routes();
    x.log_softmax_into(1, &mut engine, Dest::overwrite(&mut out))?;
    let log_routes = take_broadcast_routes();
    x.masked_softmax_into(&mask, 1, &mut engine, Dest::overwrite(&mut out))?;
    let masked_routes = take_broadcast_routes();
    x.masked_log_softmax_into(&mask, 1, &mut engine, Dest::overwrite(&mut out))?;
    let masked_log_routes = take_broadcast_routes();
    let after = cpu_softmax_row_kernel_count();
    let norm_before = cpu_norm_row_kernel_count();
    x.layer_norm_into(
        1,
        Some(&weight),
        Some(&bias),
        1e-5,
        &mut engine,
        Dest::overwrite(&mut out),
    )?;
    let layer_routes = take_broadcast_routes();
    x.rms_norm_into(
        1,
        Some(&weight),
        Some(&bias),
        1e-5,
        &mut engine,
        Dest::overwrite(&mut out),
    )?;
    let rms_routes = take_broadcast_routes();
    let norm_after = cpu_norm_row_kernel_count();
    set_broadcast_route_observation(false);

    assert_eq!(
        after - before,
        4,
        "all four softmax overwrite destinations must reach SoftmaxRow"
    );
    assert_eq!(
        norm_after - norm_before,
        2,
        "layer_norm_into and rms_norm_into must reach NormRow"
    );
    for (label, routes) in [
        ("softmax_into", softmax_routes),
        ("log_softmax_into", log_routes),
        ("masked_softmax_into", masked_routes),
        ("masked_log_softmax_into", masked_log_routes),
        ("layer_norm_into", layer_routes),
        ("rms_norm_into", rms_routes),
    ] {
        assert!(
            routes.is_empty(),
            "{label} emitted composite broadcasts: {routes:?}"
        );
    }
    Ok(())
}
