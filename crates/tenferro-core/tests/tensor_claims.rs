use std::mem::{align_of, size_of};

use num_complex::{Complex32, Complex64};
use tenferro_core::tensor::{Dyn, Rank, Rk, Tensor, TensorError, Ty};

#[test]
fn claims_do_not_change_size_or_alignment() {
    fn check<D: Ty, R: Rk>() {
        assert_eq!(size_of::<Tensor<D, R>>(), size_of::<Tensor>());
        assert_eq!(align_of::<Tensor<D, R>>(), align_of::<Tensor>());
    }
    fn ranks<D: Ty>() {
        check::<D, Dyn>();
        check::<D, Rank<0>>();
        check::<D, Rank<1>>();
        check::<D, Rank<8>>();
        check::<D, Rank<9>>();
    }
    ranks::<Dyn>();
    ranks::<bool>();
    ranks::<i32>();
    ranks::<i64>();
    ranks::<f32>();
    ranks::<f64>();
    ranks::<Complex32>();
    ranks::<Complex64>();
}

#[test]
fn weakening_and_strengthening_preserve_the_same_values() {
    fn check<const N: usize>() {
        let a = Tensor::new([1; N], &[29_i64]).unwrap();
        let typed: &Tensor<i64> = &a;
        let erased: &Tensor = typed;
        let recast: Tensor<i64, Rank<N>> = erased.cast().unwrap();
        let original = a.map().unwrap();
        let dynamic = erased.map().unwrap();
        let checked = recast.map().unwrap();
        assert_eq!(original.host().unwrap().data(), &[29]);
        assert_eq!(
            original.host().unwrap().ptr(),
            dynamic.host::<i64>().unwrap().ptr()
        );
        assert_eq!(
            original.host().unwrap().ptr(),
            checked.host().unwrap().ptr()
        );
        assert!(matches!(erased.cast::<i32, Dyn>(), Err(TensorError::DType)));
        assert!(matches!(
            erased.cast::<Dyn, Rank<10>>(),
            Err(TensorError::Rank)
        ));
    }
    check::<0>();
    check::<1>();
    check::<8>();
    check::<9>();
}

#[test]
fn adopted_read_only_storage_preserves_pointer_and_releases_once() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tenferro_core::{layout::Layout, storage::ReadOnlyHost};

    let releases = Arc::new(AtomicUsize::new(0));
    let count = releases.clone();
    let mut values = vec![7_i32, 8];
    let ptr = std::ptr::NonNull::new(values.as_mut_ptr()).unwrap();
    // SAFETY: the vector owns two valid elements, never mutated after adoption.
    let owner = unsafe {
        ReadOnlyHost::new(ptr, 2, true, move || {
            drop(values);
            count.fetch_add(1, Ordering::Relaxed);
        })
    };
    let owner = match Tensor::from_read_only_host(Layout::compact(&[3]).unwrap(), owner) {
        Err((TensorError::Length, owner)) => owner,
        _ => panic!("out-of-bounds adoption must return the owner"),
    };
    let tensor = Tensor::from_read_only_host(Layout::compact(&[2]).unwrap(), owner)
        .ok()
        .unwrap();
    let alias: Tensor<i32, Rank<1>> = tensor.cast().unwrap();
    assert_eq!(alias.map().unwrap().host().unwrap().ptr(), ptr.as_ptr());
    assert_eq!(alias.map().unwrap().host().unwrap().data(), &[7, 8]);
    drop(tensor);
    assert_eq!(releases.load(Ordering::Relaxed), 0);
    drop(alias);
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

#[test]
fn padded_foreign_tensor_requires_span_initialisation_before_mapping() {
    use std::mem::MaybeUninit;
    use tenferro_core::{layout::Layout, storage::ReadOnlyHost};

    let mut values = Box::new([
        MaybeUninit::new(7_i32),
        MaybeUninit::uninit(),
        MaybeUninit::new(8),
    ]);
    let ptr = std::ptr::NonNull::new(values.as_mut_ptr().cast::<i32>()).unwrap();
    // SAFETY: the allocation remains stable and immutable, and no guarantee
    // about the initialisation of padding is supplied.
    let owner = unsafe { ReadOnlyHost::new(ptr, 3, false, move || drop(values)) };
    let tensor = Tensor::from_read_only_host(Layout::new(&[2], &[2], 0).unwrap(), owner)
        .ok()
        .unwrap();
    assert!(matches!(tensor.map(), Err(TensorError::Uninitialised)));
    let erased: &Tensor = &tensor;
    assert!(matches!(erased.map(), Err(TensorError::Uninitialised)));
}
