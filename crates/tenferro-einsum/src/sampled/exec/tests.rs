//! Unit tests of the sampled executor.

use std::cell::Cell;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Tensor;

use crate::{SampleOptions, SampledEinsumPlan, SampledStepKind, Samples};

thread_local! {
    pub(super) static FORCE_STAGED: Cell<bool> = const { Cell::new(false) };
}

/// The device route (contract each chunk, copy it into a rank-3 window)
/// on the host engine: same result as the view-window route, in several
/// chunks, with a configuration axis that is neither first nor last.
#[test]
fn staged_windows_equal_view_windows() {
    let a = Tensor::from_vec_col_major(
        vec![2, 4, 3],
        (0..24)
            .map(|v| f64::from(v) * 0.25 - 2.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let b = Tensor::from_vec_col_major(
        vec![3, 2, 3],
        (0..18)
            .map(|v| 1.5 - f64::from(v) * 0.125)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    // Sampled i (extent 4) on a and k (extent 2) on b; a, b, c stay dense.
    let spec = "aib,bkc->aikc";
    let (i, k) = (u32::from(b'i'), u32::from(b'k'));
    let samples = Samples::new([i, k], 5, vec![0, 3, 1, 2, 2, 0, 1, 1, 0, 1]);
    let mut multi_chunk = false;
    // Caps that give one-row chunks, a shorter last chunk, and a single chunk.
    for cap in [8, 20, 1000] {
        let options = SampleOptions::default()
            .max_chunk_elements(cap)
            .outer_select_ratio(0.0);
        let plan = SampledEinsumPlan::prepare(&[&a, &b], spec, &samples, &options).unwrap();
        multi_chunk |= plan
            .report()
            .steps
            .iter()
            .any(|s| matches!(s.kind, SampledStepKind::Pairs { chunks } if chunks > 1));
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
    assert!(multi_chunk, "a cap must split the pairs step into chunks");
}
