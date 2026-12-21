//! #2143 item 1 and #3138: session composites must broadcast as metadata views
//! rather than materializing, and CPU `softmax`/`masked_softmax` on any axis
//! must route directly through the fused `SoftmaxRow` kernel, and CPU
//! `layer_norm` through the fused `NormRow` kernel, with zero composite
//! broadcasts. The view-only property of the remaining composite broadcasts is
//! covered by the `composite::session` unit tests.

use tenferro_cpu::{cpu_norm_row_kernel_count, cpu_softmax_row_kernel_count, CpuEngine};
use tenferro_runtime::composite::{set_broadcast_route_observation, take_broadcast_routes};
use tenferro_runtime::{CoreOps, TypedTensor};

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
