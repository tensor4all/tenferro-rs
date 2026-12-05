//! Dtype-erased tensors, views and their conversions to and from the typed family.

pub(in crate::types) mod group;
pub(in crate::types) mod read_write;
pub(in crate::types) mod scalar;
pub(in crate::types) mod tensor;
pub(in crate::types) mod value;
pub(in crate::types) mod view;

use crate::types::layout::tensor_layout_error;
use crate::types::{shape_vec, TensorScalar, TypedTensorView};
use std::mem::{align_of, size_of};
use tenferro_tensor_core::TensorRank;

fn cast_view_slice<S: 'static, T: TensorScalar>(source: &[S]) -> crate::Result<&[T]> {
    if size_of::<S>() != size_of::<T>() || align_of::<S>() != align_of::<T>() {
        return Err(crate::Error::invalid_argument(
            "TensorView::as_slice",
            "dtype",
            "matching dtypes must have identical scalar layout",
        ));
    }
    // SAFETY: the dtype check above is exhaustive over the sealed scalar set;
    // equal size/alignment preserve the element boundaries and the source
    // slice remains borrowed for the returned lifetime.
    Ok(unsafe { std::slice::from_raw_parts(source.as_ptr().cast::<T>(), source.len()) })
}

/// Re-layout a borrowed typed view while keeping its buffer, retained root and
/// placement.
///
/// #2143 item 1: an eager implicit broadcast is a metadata change, so the view
/// keeps reading the same storage through zero strides instead of copying the
/// broadcast tensor into a fresh allocation.
fn broadcast_typed_view<'a, T: 'static, R: TensorRank>(
    view: TypedTensorView<'a, T, R>,
    shape: &[usize],
    dims: &[usize],
) -> crate::Result<TypedTensorView<'a, T, R>> {
    let shape = R::shape_from_vec(shape_vec(shape))
        .map_err(|err| tensor_layout_error("TensorRead::broadcast_in_dim_view", err))?;
    let layout = view
        .layout()
        .broadcast_in_dim_view::<R>(shape, dims, view.backing_len())
        .map_err(|err| tensor_layout_error("TensorRead::broadcast_in_dim_view", err))?;
    Ok(TypedTensorView {
        buffer: view.buffer,
        root: view.root,
        layout,
        placement: view.placement,
        _representation: std::marker::PhantomData,
    })
}
