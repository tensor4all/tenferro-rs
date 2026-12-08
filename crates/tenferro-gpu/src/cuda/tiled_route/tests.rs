use super::*;
use t4a_cuda_kernels::select_tile_axes;

fn layout(extents: &[i64], strides: &[i64], offset: i64) -> Layout {
    Layout::new(extents, strides, offset).expect("layout")
}

/// A 64 x 48 destination and its transposed operand: the shape `select_tile_axes` tiles.
fn transposed_pair(offset: i64) -> (Layout, Layout) {
    (
        layout(&[64, 48], &[1, 64], 0),
        layout(&[64, 48], &[48, 1], offset),
    )
}

#[test]
fn a_plain_transposed_matrix_takes_the_tiled_route() {
    let (out, input) = transposed_pair(0);
    assert!(select_tile_axes(&out, &[input.as_ref()]).is_some());
    assert_eq!(tiled_refusal(&out, &[&input]), None);
    assert!(require_tiled_operands(&out, &[&input]).is_ok());
}

#[test]
fn an_offset_operand_is_refused_even_though_the_planner_would_tile_it() {
    let (out, input) = transposed_pair(7);
    assert!(
        select_tile_axes(&out, &[input.as_ref()]).is_some(),
        "select_tile_axes alone does not look at the offset"
    );
    assert_eq!(tiled_refusal(&out, &[&input]), Some(TiledRefusal::Offset));
    assert!(matches!(
        require_tiled_operands(&out, &[&input]),
        Err(crate::Error::Unsupported { .. })
    ));
    // An offset on the other operand of a binary launch, and on the destination.
    let (out, lhs) = transposed_pair(0);
    let rhs = layout(&[64, 48], &[48, 1], 3);
    assert_eq!(
        tiled_refusal(&out, &[&lhs, &rhs]),
        Some(TiledRefusal::Offset)
    );
    let shifted_out = layout(&[64, 48], &[1, 64], 5);
    assert_eq!(
        tiled_refusal(&shifted_out, &[&lhs]),
        Some(TiledRefusal::Offset)
    );
}

#[test]
fn a_broadcast_operand_is_refused() {
    let (out, lhs) = transposed_pair(0);
    // Stride 0 along the second axis: a column repeated over 48 columns.
    let rhs = layout(&[64, 48], &[1, 0], 0);
    assert!(select_tile_axes(&out, &[lhs.as_ref(), rhs.as_ref()]).is_some());
    assert_eq!(
        tiled_refusal(&out, &[&lhs, &rhs]),
        Some(TiledRefusal::Broadcast)
    );
    assert!(matches!(
        require_tiled_operands(&out, &[&lhs, &rhs]),
        Err(crate::Error::Unsupported { .. })
    ));
}

#[test]
fn a_batched_launch_is_refused() {
    let out = layout(&[64, 48, 3], &[1, 64, 3072], 0);
    let input = layout(&[64, 48, 3], &[48, 1, 3072], 0);
    assert!(select_tile_axes(&out, &[input.as_ref()]).is_some());
    assert_eq!(tiled_refusal(&out, &[&input]), Some(TiledRefusal::Batched));
    assert!(matches!(
        require_tiled_operands(&out, &[&input]),
        Err(crate::Error::Unsupported { .. })
    ));
}

#[test]
fn extent_one_axes_are_not_batch_axes_and_stride_zero_on_them_is_not_broadcast() {
    let out = layout(&[64, 48, 1], &[1, 64, 3072], 0);
    let input = layout(&[64, 48, 1], &[48, 1, 0], 0);
    assert_eq!(tiled_refusal(&out, &[&input]), None);
}

#[test]
fn the_refusal_message_names_the_reason_and_the_strided_fallback() {
    let (out, input) = transposed_pair(7);
    let message = require_tiled_operands(&out, &[&input])
        .expect_err("offset is refused")
        .to_string();
    assert!(message.contains("nonzero offset"), "{message}");
    assert!(message.contains("strided entry"), "{message}");
}

// The call sites in `structural/elementwise_layout.rs` consult only `tiled_axes`: these tests pin
// that it hands back no tile axes (so the launch stays on the strided entry) for every refusal
// class, and does hand them back for the plain transposed case. Removing the `tiled_refusal`
// guard from `tiled_axes` makes each refusal test below fail, because `select_tile_axes` alone
// returns `Some` for all of these layouts.

#[test]
fn tiled_axes_serves_the_plain_transposed_matrix() {
    let (out, input) = transposed_pair(0);
    let axes = tiled_axes(&out, &[&input]).expect("tiled");
    assert_eq!(
        Some(axes),
        select_tile_axes(&out, &[input.as_ref()]),
        "the route takes exactly the planner's axes"
    );
}

#[test]
fn tiled_axes_keeps_an_offset_operand_on_the_strided_entry() {
    let (out, input) = transposed_pair(7);
    assert!(select_tile_axes(&out, &[input.as_ref()]).is_some());
    assert_eq!(tiled_axes(&out, &[&input]), None);
    let (out, lhs) = transposed_pair(0);
    let rhs = layout(&[64, 48], &[48, 1], 3);
    assert!(select_tile_axes(&out, &[lhs.as_ref(), rhs.as_ref()]).is_some());
    assert_eq!(tiled_axes(&out, &[&lhs, &rhs]), None);
    let shifted_out = layout(&[64, 48], &[1, 64], 5);
    assert!(select_tile_axes(&shifted_out, &[lhs.as_ref()]).is_some());
    assert_eq!(tiled_axes(&shifted_out, &[&lhs]), None);
}

#[test]
fn tiled_axes_keeps_a_broadcast_operand_on_the_strided_entry() {
    let (out, lhs) = transposed_pair(0);
    let rhs = layout(&[64, 48], &[1, 0], 0);
    assert!(select_tile_axes(&out, &[lhs.as_ref(), rhs.as_ref()]).is_some());
    assert_eq!(tiled_axes(&out, &[&lhs, &rhs]), None);
}

#[test]
fn tiled_axes_keeps_a_batched_launch_on_the_strided_entry() {
    let out = layout(&[64, 48, 3], &[1, 64, 3072], 0);
    let input = layout(&[64, 48, 3], &[48, 1, 3072], 0);
    assert!(select_tile_axes(&out, &[input.as_ref()]).is_some());
    assert_eq!(tiled_axes(&out, &[&input]), None);
}

#[test]
fn the_dispatcher_guard_refuses_each_class_before_planning() {
    // `Dispatcher::tiled_{unary,binary}` call `require_tiled_operands` first; it must refuse
    // every class by itself, independent of `tiled_axes`.
    let (out, offset_in) = transposed_pair(7);
    let (_, lhs) = transposed_pair(0);
    let broadcast = layout(&[64, 48], &[1, 0], 0);
    let batched_out = layout(&[64, 48, 3], &[1, 64, 3072], 0);
    let batched_in = layout(&[64, 48, 3], &[48, 1, 3072], 0);
    for (name, result, expect) in [
        (
            "offset",
            require_tiled_operands(&out, &[&offset_in]),
            "nonzero offset",
        ),
        (
            "broadcast",
            require_tiled_operands(&out, &[&lhs, &broadcast]),
            "broadcast",
        ),
        (
            "batched",
            require_tiled_operands(&batched_out, &[&batched_in]),
            "batched",
        ),
    ] {
        let message = result.expect_err(name).to_string();
        assert!(message.contains(expect), "{name}: {message}");
        assert!(message.contains("strided entry"), "{name}: {message}");
    }
}

#[test]
fn the_staged_tile_fits_the_exported_shared_memory_budget() {
    // One 33-pitch tile of the widest element (complex128, 16 bytes).
    let tile = u64::from(t4a_cuda_kernels::ELEMENTWISE_TILE);
    assert!(tile * (tile + 1) * 16 <= TILED_MAX_SHARED_BYTES);
}
