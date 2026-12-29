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
