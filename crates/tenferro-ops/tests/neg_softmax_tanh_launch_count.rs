#![cfg(feature = "path-counters")]

//! Single-binary launch-count verification for `NegSoftmaxTanh` using the
//! process-global `path-counters` feature.

use tenferro_core::{op::apply, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    path_counters::{reset, snapshot},
    Map, NegSoftmaxTanh, Softmax, UnaryOp,
};

#[test]
fn neg_softmax_tanh_is_single_launch_across_all_schedules() {
    let mut e = serial();

    // Contiguous short row, contiguous long row, and tiled strided axis.
    let cases: &[(&[usize], usize)] = &[(&[64, 16], 0), (&[20_000], 0), (&[32, 32], 1)];

    for &(shape, axis) in cases {
        let n: usize = shape.iter().product();
        let x = Tensor::from_host_buffer(
            tenferro_core::layout::Layout::compact(shape).unwrap(),
            vec![0.25_f64; n].into(),
        )
        .ok()
        .unwrap()
        .into_dyn();

        reset();
        let _ = apply(&NegSoftmaxTanh::new(axis), &mut e, [&x]).unwrap();
        let c = snapshot();
        assert_eq!(c.neg_softmax_tanh, 1, "shape={shape:?} axis={axis}");
        assert_eq!(c.map_direct, 0, "shape={shape:?} axis={axis}");
        assert_eq!(c.map_strided, 0, "shape={shape:?} axis={axis}");

        // Compare against the 3-op composite chain (2 Map calls + 1 Softmax call).
        reset();
        let t = apply(&Map::unary(UnaryOp::Tanh), &mut e, [&x]).unwrap();
        let s = apply(&Softmax::plain(axis), &mut e, [&t]).unwrap();
        let _ = apply(&Map::unary(UnaryOp::Neg), &mut e, [&s]).unwrap();
        let c_comp = snapshot();
        assert_eq!(c_comp.neg_softmax_tanh, 0);
        assert_eq!(c_comp.map_direct + c_comp.map_strided, 2);
    }
}
