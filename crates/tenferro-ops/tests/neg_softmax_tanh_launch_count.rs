#![cfg(feature = "path-counters")]

//! Single-binary op/kernel entry-count verification for `NegSoftmaxTanh` using
//! the process-global `path-counters` feature.
//!
//! The counters measure op/kernel entries (1 fused entry vs. 3 composite
//! entries: 2 `Map` + 1 `Softmax`), not thread-pool scheduler dispatches (the
//! parallel long-row chunked schedule fans out across three barriered passes
//! within that single op/kernel entry).

use tenferro_core::{op::apply, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    path_counters::{reset, snapshot, PathCounts},
    Map, NegSoftmaxTanh, Softmax, UnaryOp,
};

fn chain_entries(c: PathCounts) -> u64 {
    c.neg_softmax_tanh + c.softmax + c.map_direct + c.map_strided
}

#[test]
fn neg_softmax_tanh_is_single_op_entry_across_all_schedules() {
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
        assert_eq!(c.softmax, 0, "shape={shape:?} axis={axis}");
        assert_eq!(c.map_direct, 0, "shape={shape:?} axis={axis}");
        assert_eq!(c.map_strided, 0, "shape={shape:?} axis={axis}");
        assert_eq!(chain_entries(c), 1, "shape={shape:?} axis={axis}");

        // Compare against the 3-op composite chain (2 Map + 1 Softmax = 3 op/kernel entries).
        reset();
        let t = apply(&Map::unary(UnaryOp::Tanh), &mut e, [&x]).unwrap();
        let s = apply(&Softmax::plain(axis), &mut e, [&t]).unwrap();
        let _ = apply(&Map::unary(UnaryOp::Neg), &mut e, [&s]).unwrap();
        let c_comp = snapshot();
        assert_eq!(c_comp.neg_softmax_tanh, 0, "shape={shape:?} axis={axis}");
        assert_eq!(c_comp.softmax, 1, "shape={shape:?} axis={axis}");
        assert_eq!(
            c_comp.map_direct + c_comp.map_strided,
            2,
            "shape={shape:?} axis={axis}"
        );
        assert_eq!(chain_entries(c_comp), 3, "shape={shape:?} axis={axis}");
    }

    // Non-compact (transposed) input also executes in 1 fused op/kernel entry vs. 3 composite.
    let base = Tensor::from_host_buffer(
        tenferro_core::layout::Layout::compact(&[64, 32]).unwrap(),
        vec![0.25_f64; 64 * 32].into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let x_t = base.t().into_dyn();
    for axis in [0, 1] {
        reset();
        let _ = apply(&NegSoftmaxTanh::new(axis), &mut e, [&x_t]).unwrap();
        let c = snapshot();
        assert_eq!(c.neg_softmax_tanh, 1, "transposed axis={axis}");
        assert_eq!(c.softmax, 0, "transposed axis={axis}");
        assert_eq!(c.map_direct, 0, "transposed axis={axis}");
        assert_eq!(c.map_strided, 0, "transposed axis={axis}");
        assert_eq!(chain_entries(c), 1, "transposed axis={axis}");

        reset();
        let t = apply(&Map::unary(UnaryOp::Tanh), &mut e, [&x_t]).unwrap();
        let s = apply(&Softmax::plain(axis), &mut e, [&t]).unwrap();
        let _ = apply(&Map::unary(UnaryOp::Neg), &mut e, [&s]).unwrap();
        let c_comp = snapshot();
        assert_eq!(c_comp.neg_softmax_tanh, 0, "transposed axis={axis}");
        assert_eq!(c_comp.softmax, 1, "transposed axis={axis}");
        assert_eq!(
            c_comp.map_direct + c_comp.map_strided,
            2,
            "transposed axis={axis}"
        );
        assert_eq!(chain_entries(c_comp), 3, "transposed axis={axis}");
    }
}
