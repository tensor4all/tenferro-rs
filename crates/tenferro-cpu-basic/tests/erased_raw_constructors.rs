//! Retained compatibility wrappers around the erased raw strided constructors.
//!
//! In-tree callers moved to the safe constructors in #3481; these wrappers stay
//! published for the API freeze, so pin that they still build valid descriptors.

use std::mem::{size_of_val, MaybeUninit};
use std::slice;

use strided_basic::KernelDType;
use tenferro_cpu_basic::{
    erased_raw_strided_mut, erased_raw_strided_ptr, erased_raw_strided_ref,
    erased_raw_strided_uninit_mut,
};

fn f64_bytes(data: &[f64]) -> &[u8] {
    // SAFETY: `u8` has alignment one and the returned bytes borrow `data`.
    unsafe { slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) }
}

#[test]
fn erased_raw_constructors_preserve_layout_and_storage() {
    let values = [1.5_f64, -2.5];
    let bytes = f64_bytes(&values);
    let dims = [2_usize];
    let strides = [1_isize];

    // SAFETY: `bytes` is aligned initialized f64 storage of two elements and the
    // layout stays in bounds.
    let borrowed = unsafe { erased_raw_strided_ref(KernelDType::F64, bytes, &dims, &strides, 0) }
        .expect("valid f64 layout");
    assert_eq!(borrowed.dtype(), KernelDType::F64);
    assert_eq!(borrowed.dims(), &dims);
    assert_eq!(borrowed.strides(), &strides);
    assert_eq!(borrowed.offset(), 0);
    assert_eq!(borrowed.data_as::<f64>().unwrap(), &values);

    // SAFETY: `bytes` is aligned initialized f64 storage of two elements and the
    // layout stays in bounds.
    let pointer = unsafe { erased_raw_strided_ptr(KernelDType::F64, bytes, &dims, &strides, 0) }
        .expect("valid f64 layout");
    assert_eq!(pointer.dtype(), KernelDType::F64);
    assert_eq!(pointer.dims(), &dims);
    assert_eq!(pointer.strides(), &strides);
    assert_eq!(pointer.offset(), 0);
    // SAFETY: `bytes` is immutable for the whole test and the pointer descriptor
    // borrows the same initialized storage without a mutable alias.
    let pointer_ref =
        unsafe { pointer.try_as_ref_after_no_overlap() }.expect("initialized pointer");
    assert_eq!(pointer_ref.data_as::<f64>().unwrap(), &values);

    let mut owned = [0.0_f64, 0.0];
    let owned_len = size_of_val(&owned);
    {
        // SAFETY: `owned` is exclusively borrowed and `u8` has alignment one.
        let owned_bytes =
            unsafe { slice::from_raw_parts_mut(owned.as_mut_ptr().cast::<u8>(), owned_len) };
        // SAFETY: `owned_bytes` is aligned initialized f64 storage of two
        // elements, exclusively borrowed for this scope, and the layout stays in
        // bounds.
        let mut writable =
            unsafe { erased_raw_strided_mut(KernelDType::F64, owned_bytes, &dims, &strides, 0) }
                .expect("valid f64 layout");
        assert_eq!(writable.dtype(), KernelDType::F64);
        assert_eq!(writable.dims(), &dims);
        assert_eq!(writable.strides(), &strides);
        assert_eq!(writable.offset(), 0);
        writable
            .data_as_mut::<f64>()
            .unwrap()
            .copy_from_slice(&values);
    }
    assert_eq!(owned, values);

    #[repr(align(8))]
    struct AlignedUninit([MaybeUninit<u8>; 16]);
    let mut uninit = AlignedUninit([MaybeUninit::uninit(); 16]);
    // SAFETY: the aligned buffer holds two uninitialized f64 slots, the borrow
    // is exclusive, and the layout stays in bounds.
    let mut uninit_view = unsafe {
        erased_raw_strided_uninit_mut(KernelDType::F64, &mut uninit.0, &dims, &strides, 0)
    }
    .expect("valid uninitialized f64 layout");
    assert_eq!(uninit_view.dtype(), KernelDType::F64);
    assert_eq!(uninit_view.dims(), &dims);
    assert_eq!(uninit_view.strides(), &strides);
    assert_eq!(uninit_view.offset(), 0);
    assert_eq!(uninit_view.data_as_uninit_mut::<f64>().unwrap().len(), 2);
}
