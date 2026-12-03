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
    // a[a, x, i, y, z] and b[x, y, k, c]: the pairs result is [a, c, x, p, y]
    // (left-free, right-free, then the batch labels x, p, y in the left order).
    // `z` is summed on the left alone, so the step is not a GEMM and keeps the
    // gather on its children's own layout (#2862).
    let a = Tensor::from_vec_col_major(
        vec![2, 2, 4, 3, 2],
        (0..96)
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
    let spec = "axiyz,xykc->axiykc";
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

/// #2862: a GEMM-shaped pair step is planned on `[M, K, B, P]` / `[K, N, B, P]`
/// children with the pair axis last, and the grouped CPU route gives the same
/// result as the chunked gather on that layout (forced through the staged
/// device route on the host) while gathering no pair rows, for f64 and c64.
#[test]
fn grouped_pairs_equal_the_gather_and_gather_no_pair_rows() {
    use tenferro_tensor::Complex64;
    // a[a, x, i, y, j] and b[x, j, y, k, c]: j is summed (K), x and y are
    // batch labels (B), a and c the free labels (M, N), i and k sampled.
    let (sa, sb) = (vec![2, 2, 4, 3, 3], vec![2, 3, 3, 2, 3]);
    let (na, nb) = (sa.iter().product::<usize>(), sb.iter().product::<usize>());
    let spec = "axiyj,xjykc->axiykc";
    let (i, k) = (u32::from(b'i'), u32::from(b'k'));
    let samples = Samples::new([i, k], 6, vec![0, 3, 1, 2, 2, 0, 1, 1, 0, 1, 0, 1]);
    let fa: Vec<f64> = (0..na).map(|v| (v as f64) * 0.25 - 3.0).collect();
    let fb: Vec<f64> = (0..nb).map(|v| 1.5 - (v as f64) * 0.125).collect();
    for complex in [false, true] {
        let (a, b) = if complex {
            let c = |v: &[f64], s: f64| -> Vec<Complex64> {
                v.iter().map(|&x| Complex64::new(x, s * x + 0.5)).collect()
            };
            (
                Tensor::from_vec_col_major(sa.clone(), c(&fa, 0.5)).unwrap(),
                Tensor::from_vec_col_major(sb.clone(), c(&fb, -0.25)).unwrap(),
            )
        } else {
            (
                Tensor::from_vec_col_major(sa.clone(), fa.clone()).unwrap(),
                Tensor::from_vec_col_major(sb.clone(), fb.clone()).unwrap(),
            )
        };
        for cap in [8, 400, 1000] {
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
            let g = step.grouped.expect("a GEMM-shaped step is grouped");
            assert_eq!((g.m, g.k, g.n, g.batch), (2, 3, 3, 6));
            // The job descriptors of a chunk are bounded by the cap (a
            // one-row chunk is the floor), and the report counts them.
            let desc = super::super::plan::grouped_job_elements(step, g);
            assert!(step.chunk == 1 || desc <= cap, "cap {cap}: {desc}");
            if cap == 400 {
                assert!(step.chunks() > 1 && step.chunks() < step.rows());
            }
            assert_eq!(step.out_axis + 1, step.out_shape.len(), "pair axis last");
            assert_eq!(
                step.axis_left + 1,
                plan.program.slot_shapes[step.left].len()
            );
            assert_eq!(
                step.axis_right + 1,
                plan.program.slot_shapes[step.right].len()
            );

            let mut engine = CpuEngine::serial();
            let got = plan.execute_with_stats(&[&a, &b], &mut engine).unwrap();
            FORCE_STAGED.with(|f| f.set(true));
            let want = plan.execute_with_stats(&[&a, &b], &mut engine);
            FORCE_STAGED.with(|f| f.set(false));
            let want = want.unwrap();
            assert_eq!(got.0.shape(), want.0.shape());
            let pairs = 2 * step.rows();
            assert_eq!(
                got.1.gathered_rows + pairs,
                want.1.gathered_rows,
                "cap {cap}"
            );
            // The report is the conservative bound: it keeps the larger of the
            // gather and the descriptors, the run holds only the descriptors.
            assert!(
                got.1.peak_elements <= plan.report().peak_elements,
                "cap {cap}"
            );
            assert!(plan.report().peak_elements >= want.1.peak_elements.min(got.1.peak_elements));
            if complex {
                let (g, w) = (
                    got.0.as_slice::<Complex64>().unwrap(),
                    want.0.as_slice::<Complex64>().unwrap(),
                );
                for (x, y) in g.iter().zip(w) {
                    assert!((x - y).norm() <= 1e-12 * (1.0 + y.norm()), "{x} vs {y}");
                }
            } else {
                let (g, w) = (
                    got.0.as_slice::<f64>().unwrap(),
                    want.0.as_slice::<f64>().unwrap(),
                );
                for (x, y) in g.iter().zip(w) {
                    assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()), "{x} vs {y}");
                }
            }
        }
    }
}

/// #2862: two M labels and two K labels whose order differs between the
/// children, on operand children (relaid out, not temporaries): the grouped
/// route must agree with the gather and gather no pair rows.
#[test]
fn grouped_pairs_with_several_m_and_k_labels_equal_the_gather() {
    // a[a, j, b, x, i, l] and b[l, x, j, k, c]: a, b are M, c is N, j, l are K
    // (in the opposite order on the right), x is the batch label.
    let (sa, sb) = (vec![2, 3, 2, 2, 4, 2], vec![2, 2, 3, 3, 2]);
    let (na, nb) = (sa.iter().product::<usize>(), sb.iter().product::<usize>());
    let spec = "ajbxil,lxjkc->abcxik";
    let (i, k) = (u32::from(b'i'), u32::from(b'k'));
    let samples = Samples::new([i, k], 4, vec![0, 3, 1, 2, 2, 2, 0, 1]);
    let a = Tensor::from_vec_col_major(
        sa,
        (0..na)
            .map(|v| (v as f64) * 0.125 - 3.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let b = Tensor::from_vec_col_major(
        sb,
        (0..nb)
            .map(|v| 1.0 - (v as f64) * 0.0625)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let options = SampleOptions::default()
        .max_chunk_elements(1000)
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
    let g = step.grouped.expect("a GEMM-shaped step is grouped");
    assert_eq!((g.m, g.k, g.n, g.batch), (4, 6, 2, 2));
    let mut engine = CpuEngine::serial();
    let got = plan.execute_with_stats(&[&a, &b], &mut engine).unwrap();
    FORCE_STAGED.with(|f| f.set(true));
    let want = plan.execute_with_stats(&[&a, &b], &mut engine);
    FORCE_STAGED.with(|f| f.set(false));
    let want = want.unwrap();
    assert_eq!(got.0.shape(), want.0.shape());
    assert_eq!(got.1.gathered_rows + 2 * step.rows(), want.1.gathered_rows);
    let (g, w) = (
        got.0.as_slice::<f64>().unwrap(),
        want.0.as_slice::<f64>().unwrap(),
    );
    for (x, y) in g.iter().zip(w) {
        assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()), "{x} vs {y}");
    }
}
