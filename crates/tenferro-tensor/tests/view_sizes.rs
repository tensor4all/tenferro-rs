//! #2769 D2: the read/view/write types move by value at the public boundary, so
//! their size is bounded at today's value (688 bytes on a 64-bit target); growth
//! would silently enlarge every eager entry's memcpy.

use tenferro_tensor::{TensorRead, TensorView, TensorViewMut, TensorWrite};

const BOUND: usize = 688;

#[test]
fn view_types_do_not_grow() {
    assert!(std::mem::size_of::<TensorRead<'static>>() <= BOUND);
    assert!(std::mem::size_of::<TensorView<'static>>() <= BOUND);
    assert!(std::mem::size_of::<TensorViewMut<'static>>() <= BOUND);
    assert!(std::mem::size_of::<TensorWrite<'static>>() <= BOUND);
}
