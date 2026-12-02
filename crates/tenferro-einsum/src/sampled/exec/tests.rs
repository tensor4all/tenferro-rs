//! Unit tests of the sampled executor.

use std::cell::Cell;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Tensor;

use super::around;
use crate::sampled::plan::Instr;
use crate::{SampleOptions, SampledEinsumPlan, SampledStepKind, Samples};

thread_local! {
    pub(super) static FORCE_STAGED: Cell<bool> = const { Cell::new(false) };
}

/// The device route (contract each chunk, copy it into a rank-3 window) on the
/// host engine: same result as the view-window route, with the configuration
/// axis in the middle of the step result (prefix and suffix both larger than
/// one), for one-row chunks, a shorter last chunk, and a single chunk.
#[test]
fn staged_windows_equal_view_windows() {
    // a[a, x, i, y] and b[x, y, k, c]: the pairs result is [a, c, x, p, y]
    // (left-free, right-free, then the batch labels x, p, y in the left order).
    let a = Tensor::from_vec_col_major(
        vec![2, 2, 4, 3],
        (0..48)
            .map(|v| f64::from(v) * 0.25 - 2.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let b = Tensor::from_vec_col_major(
        vec![2, 3, 2, 3],
        (0..36)
            .map(|v| 1.5 - f64::from(v) * 0.125)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let spec = "axiy,xykc->axiykc";
    let (i, k) = (u32::from(b'i'), u32::from(b'k'));
    // Five distinct (i, k) pairs of the eight.
    let samples = Samples::new([i, k], 5, vec![0, 3, 1, 2, 2, 0, 1, 1, 0, 1]);

    let mut chunk_counts = Vec::new();
    // The cap counts 36 elements per pair (the output block): caps for one pair
    // per chunk, two (a tail of one), and all five.
    for cap in [8, 80, 1000] {
        let options = SampleOptions::default()
            .max_chunk_elements(cap)
            .outer_select_ratio(0.0);
        let plan = SampledEinsumPlan::prepare(&[&a, &b], spec, &samples, &options).unwrap();
        let step = plan
            .program
            .instrs
            .iter()
            .find_map(|instr| match instr {
                Instr::Pairs(step) => Some(step),
                _ => None,
            })
            .expect("a pairs step");
        let [prefix, _, suffix] = around(&step.out_shape, step.out_axis);
        assert!(
            0 < step.out_axis
                && step.out_axis + 1 < step.out_shape.len()
                && prefix > 1
                && suffix > 1,
            "the window axis must be interior: {:?} axis {}",
            step.out_shape,
            step.out_axis
        );
        let kind = &plan.report().steps[0].kind;
        let SampledStepKind::Pairs { chunks } = kind else {
            panic!("expected a pairs step, got {kind:?}");
        };
        chunk_counts.push(*chunks);

        let mut engine = CpuEngine::serial();
        let want = plan.execute_with_stats(&[&a, &b], &mut engine).unwrap();
        FORCE_STAGED.with(|f| f.set(true));
        let got = plan.execute_with_stats(&[&a, &b], &mut engine);
        FORCE_STAGED.with(|f| f.set(false));
        let got = got.unwrap();
        assert_eq!(got.0.shape(), want.0.shape(), "cap {cap}");
        assert_eq!(
            got.0.as_slice::<f64>().unwrap(),
            want.0.as_slice::<f64>().unwrap(),
            "cap {cap}"
        );
        assert_eq!(got.1.chunks, want.1.chunks, "cap {cap}");
        assert_eq!(got.1.gathered_rows, want.1.gathered_rows, "cap {cap}");
    }
    assert_eq!(chunk_counts, vec![5, 3, 1], "one-row, shorter tail, single");
}

/// The offset route (rows of the slots read in place by one grouped GEMM job
/// per pair and batch index) equals the gathered route on a fixed input, and
/// gathers no pair rows. a[a, k, x, i] and b[k, c, x, j] have the pair axis
/// last in both slots and the labels in `[M, K, B, p]` / `[K, N, B, p]` order,
/// so the step takes the route; small-integer values make both routes exact.
#[test]
fn offset_route_equals_gathered_route_and_gathers_nothing() {
    let a = Tensor::from_vec_col_major(
        vec![2, 3, 2, 4],
        (0..48).map(|v| f64::from(v % 7) - 3.0).collect::<Vec<_>>(),
    )
    .unwrap();
    let b = Tensor::from_vec_col_major(
        vec![3, 2, 2, 3],
        (0..36).map(|v| f64::from(v % 5) - 2.0).collect::<Vec<_>>(),
    )
    .unwrap();
    let (i, j) = (u32::from(b'i'), u32::from(b'j'));
    // Five distinct (i, j) pairs of the twelve; the left row 3 and right row 0 repeat.
    let samples = Samples::new([i, j], 6, vec![0, 3, 1, 3, 2, 0, 1, 2, 0, 0, 1, 1]);
    let options = SampleOptions::default().outer_select_ratio(0.0);
    let plan =
        SampledEinsumPlan::prepare(&[&a, &b], "akxi,kcxj->acxij", &samples, &options).unwrap();
    let gemm = plan
        .program
        .instrs
        .iter()
        .find_map(|instr| match instr {
            Instr::Pairs(step) => step.gemm,
            _ => None,
        })
        .expect("a pairs step with in-place rows");
    assert_eq!((gemm.m, gemm.k, gemm.n, gemm.batch), (2, 3, 2, 2));

    let mut engine = CpuEngine::serial();
    let (direct, direct_stats) = plan.execute_with_stats(&[&a, &b], &mut engine).unwrap();
    FORCE_STAGED.with(|f| f.set(true));
    let gathered = plan.execute_with_stats(&[&a, &b], &mut engine);
    FORCE_STAGED.with(|f| f.set(false));
    let (gathered, gathered_stats) = gathered.unwrap();
    assert_eq!(direct.shape(), gathered.shape());
    assert_eq!(
        direct.as_slice::<f64>().unwrap(),
        gathered.as_slice::<f64>().unwrap()
    );
    assert!(gathered_stats.gathered_rows >= direct_stats.gathered_rows + 2 * 5);
}
