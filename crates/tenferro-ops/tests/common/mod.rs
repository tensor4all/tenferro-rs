#![allow(dead_code)]

use tenferro_core::{
    layout::Layout,
    tensor::{Element, Tensor},
};

/// Elements of a tensor in column-major logical order.
pub fn logical<T: Element>(tensor: &Tensor) -> Vec<T> {
    let guard = tensor.map().unwrap();
    let view = guard.host::<T>().unwrap();
    let mut offsets = vec![view.offset()];
    for (&dim, &stride) in view.dims().iter().zip(view.strides()) {
        offsets = (0..dim as isize)
            .flat_map(|i| offsets.iter().map(move |offset| offset + i * stride))
            .collect();
    }
    offsets.iter().map(|&i| view.data()[i as usize]).collect()
}

/// A 2 x 3 tensor with a gap after each column; the gaps hold `gap`.
pub fn padded<T: Element>(values: &[T; 6], gap: T) -> Tensor {
    let [a, b, c, d, e, f] = *values;
    let layout = Layout::new(&[2, 3], &[1, 3], 0).unwrap();
    Tensor::from_host_buffer(layout, vec![a, b, gap, c, d, gap, e, f].into())
        .ok()
        .unwrap()
        .into_dyn()
}

/// A caller destination with the given layout and initial `f64` values.
pub fn destination(layout: Layout, values: Vec<f64>) -> Tensor {
    Tensor::from_host_buffer(layout, values.into())
        .ok()
        .unwrap()
        .into_dyn()
}

/// Operands with the elements of `values` in three layouts.
pub fn layouts<T: Element>(values: &[T; 6]) -> [Tensor; 3] {
    let [a, b, c, d, e, f] = *values;
    let compact = Tensor::new([2, 3], values).unwrap().into_dyn();
    let permuted = Tensor::new([3, 2], &[a, c, e, b, d, f])
        .unwrap()
        .t()
        .into_dyn();
    let layout = Layout::new(&[2, 3], &[-1, -2], 5).unwrap();
    let reversed = Tensor::from_host_buffer(layout, vec![f, e, d, c, b, a].into())
        .ok()
        .unwrap()
        .into_dyn();
    [compact, permuted, reversed]
}
