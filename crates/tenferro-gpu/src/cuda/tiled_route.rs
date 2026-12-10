//! Which elementwise launches may take the tiled entries (#2973).
//!
//! `t4a_cuda_tiled_{unary,binary}` (ABI 16) are a faster walk of the layout-taking entries'
//! domain. The kernels crate documents them as bit-identical to `t4a_cuda_strided_{unary,binary}`
//! on the same arguments, and its planners (`plan_tiled_*`) call the strided planner first
//! (`src/lib.rs:2454`, `:2482` in the crates.io release 0.5.1), so a
//! layout the strided entry refuses is refused here too. Its device source treats every layout
//! the same way: each operand base is `layout.offset` plus the batch coordinates' strides
//! (`cuda/src/elementwise.cu`, `tiled_batch_base`), exactly the strided walk's `o = out.offset`
//! / `x = a.offset`, and the host passes the same bare allocation pointer to both entries.
//!
//! That equivalence is the kernels' claim, and no CUDA device has run it from this repository.
//! The tiled route is therefore restricted to the one shape the claim was measured on: a
//! two-axis, zero-offset, non-broadcast launch (a transposed matrix read). Everything else keeps
//! the strided entry, and the tiled dispatcher methods return an explicit
//! [`crate::Error::Unsupported`] if they are ever handed one:
//!
//! - [`TiledRefusal::Offset`]: any operand, or the destination, has a nonzero layout offset;
//! - [`TiledRefusal::Broadcast`]: an operand has stride 0 along an axis of extent above 1;
//! - [`TiledRefusal::Batched`]: more than two axes have extent above 1 (the tile axes are two;
//!   every other axis would be a batch axis).
//!
//! Lifting a restriction needs a CUDA run that compares the two entries on that shape.

use t4a_cuda_kernels::Layout;

/// Why a launch is not served by the tiled entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TiledRefusal {
    /// A layout has a nonzero element offset.
    Offset,
    /// An operand repeats elements (stride 0 along an axis longer than one).
    Broadcast,
    /// More than two axes of extent above one.
    Batched,
}

impl TiledRefusal {
    fn describe(self) -> &'static str {
        match self {
            Self::Offset => "a layout has a nonzero offset",
            Self::Broadcast => "an operand is broadcast (stride 0 along an axis of extent > 1)",
            Self::Batched => "more than two axes have extent > 1 (batched)",
        }
    }
}

/// The reason `out` and `operands` may not take the tiled entries, or `None` when they may.
pub(crate) fn tiled_refusal(out: &Layout, operands: &[&Layout]) -> Option<TiledRefusal> {
    if out.offset() != 0 || operands.iter().any(|operand| operand.offset() != 0) {
        return Some(TiledRefusal::Offset);
    }
    let extents = out.extents();
    let broadcast = operands.iter().any(|operand| {
        operand
            .strides()
            .iter()
            .zip(extents)
            .any(|(&stride, &extent)| stride == 0 && extent > 1)
    });
    if broadcast {
        return Some(TiledRefusal::Broadcast);
    }
    if extents.iter().filter(|&&extent| extent > 1).count() > 2 {
        return Some(TiledRefusal::Batched);
    }
    None
}

/// The tile axes when the launch may take the tiled entries: `select_tile_axes` picks them and
/// [`tiled_refusal`] finds no offset, broadcast or batch axis. `None` keeps the launch on the
/// layout-taking strided entry. This is the only gate the call sites in
/// `structural/elementwise_layout.rs` consult.
pub(crate) fn tiled_axes(out: &Layout, operands: &[&Layout]) -> Option<t4a_cuda_kernels::TileAxes> {
    if tiled_refusal(out, operands).is_some() {
        return None;
    }
    let refs: Vec<_> = operands.iter().map(|layout| layout.as_ref()).collect();
    t4a_cuda_kernels::select_tile_axes(out, &refs)
}

/// The per-block shared-memory budget the kernels' tiled planner checks a launch against
/// (`DEFAULT_SHARED_BYTES` of the kernels crate, 0.5.1): each staged tile takes
/// `ELEMENTWISE_TILE * (ELEMENTWISE_TILE + 1)` elements per staged operand.
pub const TILED_MAX_SHARED_BYTES: u64 = t4a_cuda_kernels::DEFAULT_SHARED_BYTES;

/// The explicit refusal a tiled dispatcher method returns for a launch it does not serve.
///
/// # Errors
///
/// [`crate::Error::Unsupported`] naming the [`TiledRefusal`].
pub(crate) fn require_tiled_operands(out: &Layout, operands: &[&Layout]) -> crate::Result<()> {
    match tiled_refusal(out, operands) {
        None => Ok(()),
        Some(refusal) => Err(crate::Error::unsupported(
            "cuda tiled elementwise",
            format!(
                "{}; the layout-taking strided entry serves this launch",
                refusal.describe()
            ),
        )),
    }
}

#[cfg(test)]
#[path = "tiled_route/tests.rs"]
mod tests;
