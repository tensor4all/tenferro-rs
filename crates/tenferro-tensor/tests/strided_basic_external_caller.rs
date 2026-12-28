//! External-caller integration test for #3439: pass borrowed tenferro host
//! views to `strided_basic::copy_scale_raw` without materializing a contiguous
//! input or adding a production adapter.
//!
//! The test uses only the public `tenferro-tensor` surface (`TensorRead` /
//! `TensorWrite` host access, shapes, strides and offsets, plus the typed host
//! views reachable through the public view enums) and the workspace-compatible
//! `strided-basic` raw copy API.
//!
//! Run it with:
//! `cargo test -p tenferro-tensor --test strided_basic_external_caller`

use strided_basic::{copy_scale_raw, RawStridedMut, RawStridedRef};
use tenferro_tensor::{
    StridedSliceSpec, Tensor, TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView,
    TypedTensorViewMut,
};

/// Scale `read` into `write` through `strided_basic::copy_scale_raw`.
///
/// The buffer origin passed to `strided_basic` is the whole backing host
/// allocation returned by the view, and the view's element offset is passed
/// exactly once; `strided_basic` applies that offset itself.
///
/// Lifetime and non-overlap requirements:
/// - The input `host_storage()` slice borrows the original storage for the
///   lifetime of `read`; `RawStridedRef` only stores that borrow and the
///   metadata slices, so no contiguous input is materialized. The local shape
///   and stride vectors live until the copy finishes, which satisfies the
///   metadata borrow of `RawStridedRef`.
/// - The destination `host_storage_mut()` is the exclusive mutable borrow of
///   the destination's entire backing allocation. Rust aliasing forbids holding
///   that `&mut` while any `&` borrow of the same allocation exists, and
///   `copy_scale_raw` also assumes source and destination do not overlap. Both
///   callers below allocate separate input and destination storage.
/// - `RawStridedMut` keeps the mutable destination borrow alive for the copy;
///   the destination view must outlive it.
fn scale_into(
    read: TensorRead<'_>,
    write: TensorWrite<'_>,
    scale: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    const OP: &str = "strided_basic_external_caller";

    let src_shape = read.shape().to_vec();
    let src_strides = read.strides()?;
    let src_offset = read.offset();

    let dst_shape = write.shape().to_vec();
    let dst_strides = write.strides()?;
    let dst_offset = write.offset();

    write.ensure_writable(OP)?;

    let src_host = read.try_host(OP)?.into_dynamic();
    let TensorView::F64(src_view) = src_host else {
        return Err(tenferro_tensor::Error::unsupported(OP, "expected an f64 input").into());
    };
    let src_storage = src_view.host_storage()?;
    let src = RawStridedRef::new(src_storage, &src_shape, &src_strides, src_offset)?;

    let dst_host = write.try_mut_host(OP)?.into_dynamic();
    let TensorViewMut::F64(mut dst_view) = dst_host else {
        return Err(tenferro_tensor::Error::unsupported(OP, "expected an f64 destination").into());
    };
    let dst_storage = dst_view.host_storage_mut()?;
    let mut dst = RawStridedMut::new(dst_storage, &dst_shape, &dst_strides, dst_offset)?;

    copy_scale_raw(&mut dst, &src, scale)?;
    Ok(())
}

#[test]
fn contiguous_input_scales_into_padded_destination() -> Result<(), Box<dyn std::error::Error>> {
    // Non-square 3x2 column-major tensor with distinct values.
    let input = Tensor::from_vec_col_major(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let input_ptr = input.as_slice::<f64>()?.as_ptr();

    // Caller-owned destination with two leading and three trailing sentinels.
    let mut destination = vec![-9.0_f64; 11];
    let destination_ptr = destination.as_ptr();
    let dest_view = TypedTensorViewMut::from_slice([3, 2], [1, 3], 2, &mut destination)?;

    scale_into(
        TensorRead::from_tensor(&input),
        TensorWrite::from_view(TensorViewMut::F64(dest_view)),
        2.0,
    )?;

    // The input stayed in its original allocation; nothing was materialized.
    assert_eq!(input.as_slice::<f64>()?.as_ptr(), input_ptr);
    assert_eq!(input.as_slice::<f64>()?, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(destination.as_ptr(), destination_ptr);

    let reference: Vec<f64> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .map(|value| value * 2.0)
        .collect();
    assert_eq!(&destination[2..8], reference.as_slice());
    assert!(destination[..2].iter().all(|&value| value == -9.0));
    assert!(destination[8..].iter().all(|&value| value == -9.0));
    Ok(())
}

#[test]
fn transposed_subview_with_offset_scales_into_padded_destination(
) -> Result<(), Box<dyn std::error::Error>> {
    // 3x4 column-major backing storage with distinct values 1..=12.
    let backing = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let backing_ptr = backing.as_ptr();
    let base = TypedTensorView::from_slice([3, 4], [1, 3], 0, &backing)?;
    let subview = base.slice_view(&[
        StridedSliceSpec::new(1, Some(3), 1),
        StridedSliceSpec::new(1, Some(4), 1),
    ])?;
    let transposed = subview.transpose_view([1, 0])?;

    assert_eq!(transposed.shape(), &[3, 2]);
    assert_eq!(transposed.strides(), &[3, 1]);
    assert_eq!(transposed.offset(), 4);
    assert!(!transposed.is_col_major_contiguous()?);
    // The view still points into the original backing allocation, and its
    // non-contiguous layout cannot be read through the compact slice accessor.
    assert_eq!(transposed.host_storage()?.as_ptr(), backing_ptr);
    let read = TensorRead::from_view(TensorView::F64(transposed.clone()));
    assert!(read.as_slice::<f64>().is_err());

    // Caller-owned destination with two leading and three trailing sentinels.
    let mut destination = vec![-7.0_f64; 11];
    let dest_view = TypedTensorViewMut::from_slice([3, 2], [1, 3], 2, &mut destination)?;

    scale_into(
        TensorRead::from_view(TensorView::F64(transposed)),
        TensorWrite::from_view(TensorViewMut::F64(dest_view)),
        2.0,
    )?;

    assert_eq!(backing.as_ptr(), backing_ptr);
    assert_eq!(
        backing,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    );

    // Logical (i, j) reads backing[4 + 3*i + j] and writes dest[2 + i + 3*j].
    let mut reference = Vec::new();
    for j in 0..2 {
        for i in 0..3 {
            reference.push(backing[4 + 3 * i + j] * 2.0);
        }
    }
    assert_eq!(reference, vec![10.0, 16.0, 22.0, 12.0, 18.0, 24.0]);
    assert_eq!(&destination[2..8], reference.as_slice());
    assert!(destination[..2].iter().all(|&value| value == -7.0));
    assert!(destination[8..].iter().all(|&value| value == -7.0));
    Ok(())
}
