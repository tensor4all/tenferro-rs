//! #2143 item 1 and #3138: session composites must broadcast as metadata views
//! rather than materializing, and CPU `softmax`/`masked_softmax` on any axis
//! must route directly through the fused `SoftmaxRow` kernel with zero
//! composite broadcasts.

use tenferro_cpu::{cpu_softmax_row_kernel_count, CpuEngine};
use tenferro_runtime::composite::{
    set_broadcast_route_observation, take_broadcast_routes, BroadcastRoute,
};
use tenferro_runtime::{CoreOps, TypedTensor};

#[test]
fn the_session_softmax_uses_fused_kernel_and_composites_broadcast_as_views(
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
    let normed = x.layer_norm(1, None, None, 1e-5, &mut engine)?;
    let norm_routes = take_broadcast_routes();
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
    assert!(
        !norm_routes.is_empty(),
        "the layer_norm composite broadcasts its reduced statistics back"
    );
    assert!(
        norm_routes
            .iter()
            .all(|route| *route == BroadcastRoute::View),
        "every composite broadcast must be a metadata view, got {norm_routes:?}"
    );
    Ok(())
}
