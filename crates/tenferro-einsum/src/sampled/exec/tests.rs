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

#[cfg(feature = "autodiff")]
fn repeated_matrices() -> Samples {
    Samples::new(
        [u32::from(b'b'), u32::from(b'g')],
        9,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 7, 2, 0, 2, 1, 0, 2, 0, 1, 1],
    )
}

#[cfg(feature = "autodiff")]
#[test]
fn packed_eager() -> Result<(), Box<dyn std::error::Error>> {
    use tenferro_tensor::{ErrorKind, ValidationKind};
    let x = Tensor::from_vec_col_major([24, 8], vec![1.0_f64; 24 * 8])?;
    let a = Tensor::from_vec_col_major([24, 16, 4], vec![2.0_f64; 24 * 16 * 4])?;
    let plan = SampledEinsumPlan::prepare(
        &[&x, &a],
        "lb,lrg->rbg",
        &repeated_matrices(),
        &SampleOptions::default(),
    )?;
    let runtime = tenferro_ad::EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let x = runtime.constant_from(x)?;
    let a = runtime.constant_from(a)?;
    let (value, stats) = runtime.with_eager_session(&mut engine, |s| {
        plan.run_eager(s, &[&x, &a], super::EagerSchedule::Automatic)
    })?;
    assert_eq!((stats.grouped_calls, stats.matrix_rows), (1, 0));
    assert_eq!(stats.chunks, 1);
    assert_eq!(stats.gathered_rows, 8 + 3 + 9 + 8 + 9);
    // Both restricted leaves stay live through the two [L, slots] tensors.
    assert_eq!(stats.peak_elements, 24 * 8 + 24 * 16 * 3 + 2 * 24 * 9);
    assert_eq!(value.value()?.as_slice::<f64>()?, &[48.0; 16 * 9]);
    runtime.with_eager_session(&mut engine, |s| {
        let (measured, stats) = plan.execute_eager_with_stats(s, &[&x, &a])?;
        assert_eq!(stats.peak_elements, plan.report().eager_peak_elements);
        assert_eq!(
            stats.peak_elements,
            24 * 8 + 24 * 16 * 3 + (24 + 24 * 16 + 16) * 8
        );
        assert_eq!(stats.gathered_rows, 8 + 3 + 2 * 8 + 9);
        assert_eq!(stats.chunks, 1);
        assert_eq!(measured.value()?.as_slice::<f64>()?, &[48.0; 16 * 9]);
        let f32_x = s.constant_from(Tensor::from_vec_col_major([24, 8], vec![1.0_f32; 24 * 8])?)?;
        for (inputs, kind) in [
            (&[&x][..], ValidationKind::InvalidArgument),
            (&[&a, &x], ValidationKind::ShapeMismatch),
            (&[&f32_x, &a], ValidationKind::DTypeMismatch),
        ] {
            for err in [
                plan.execute_eager(s, inputs).unwrap_err(),
                plan.execute_eager_with_stats(s, inputs).unwrap_err(),
            ] {
                assert_eq!(err.kind(), ErrorKind::Validation(kind));
                if kind == ValidationKind::DTypeMismatch {
                    assert!(matches!(err, tenferro_ad::Error::TensorRuntime(_)));
                } else {
                    assert!(matches!(err, tenferro_ad::Error::Extension { .. }));
                }
            }
        }
        Ok::<_, tenferro_ad::Error>(())
    })?;
    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn skewed_pairs_use_cpu_buckets() -> Result<(), Box<dyn std::error::Error>> {
    let x = Tensor::from_vec_col_major([24, 8], vec![1.0_f64; 24 * 8])?;
    let a = Tensor::from_vec_col_major([24, 16, 4], vec![2.0_f64; 24 * 16 * 4])?;
    let samples = Samples::new(
        [u32::from(b'b'), u32::from(b'g')],
        9,
        vec![7, 0, 1, 2, 3, 4, 5, 6, 7, 2, 0, 0, 0, 0, 0, 0, 1, 2],
    );
    let plan = SampledEinsumPlan::prepare(
        &[&x, &a],
        "lb,lrg->rbg",
        &samples,
        &SampleOptions::default(),
    )?;
    let runtime = tenferro_ad::EagerRuntime::new()?;
    runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
        let x = session.constant_from(x)?;
        let a = session.constant_from(a)?;
        let (value, actual) =
            plan.run_eager(session, &[&x, &a], super::EagerSchedule::Automatic)?;
        let (_, reported) = plan.execute_eager_with_stats(session, &[&x, &a])?;
        assert_eq!(
            (actual.grouped_calls, actual.matrix_rows, actual.chunks),
            (2, 3, 2)
        );
        assert!(actual.peak_elements <= reported.peak_elements);
        assert_eq!(reported.peak_elements, plan.report().eager_peak_elements);
        assert_eq!(value.value()?.as_slice::<f64>()?, &[48.0; 16 * 9]);
        Ok::<_, tenferro_ad::Error>(())
    })?;
    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn low_matrix_reuse_uses_generic_eager_pairs() -> Result<(), Box<dyn std::error::Error>> {
    // This is the matrix-selection histogram of the 64-sample regression.
    let counts = [
        3, 4, 2, 3, 2, 0, 1, 1, 2, 2, 2, 1, 1, 1, 1, 2, 3, 2, 1, 1, 3, 3, 2, 2, 2, 2, 2, 3, 5, 2,
        2, 1,
    ];
    let x = Tensor::from_vec_col_major([24, 64], vec![1.0_f64; 24 * 64])?;
    let a = Tensor::from_vec_col_major([24, 16, 32], vec![2.0_f64; 24 * 16 * 32])?;
    let matrices = counts
        .into_iter()
        .enumerate()
        .flat_map(|(matrix, count)| std::iter::repeat_n(matrix, count));
    let samples = Samples::new(
        [u32::from(b'b'), u32::from(b'g')],
        64,
        (0..64).chain(matrices).collect(),
    );
    let plan = SampledEinsumPlan::prepare(
        &[&x, &a],
        "lb,lrg->rbg",
        &samples,
        &SampleOptions::default(),
    )?;
    let runtime = tenferro_ad::EagerRuntime::new()?;
    runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
        let x = session.constant_from(x)?;
        let a = session.constant_from(a)?;
        let (value, stats) = plan.run_eager(session, &[&x, &a], super::EagerSchedule::Automatic)?;
        assert_eq!(
            (stats.grouped_calls, stats.matrix_rows, stats.chunks),
            (0, 64, 1)
        );
        assert_eq!(value.value()?.as_slice::<f64>()?, &[48.0; 16 * 64]);
        Ok::<_, tenferro_ad::Error>(())
    })?;
    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn bucketed_vector_gradient_keeps_generic_pair_order() -> Result<(), Box<dyn std::error::Error>> {
    use crate::EagerEinsumOps;

    let ad = tenferro_ad::AdContext::builder()
        .with_semantic_extension_rules(crate::semantic_ad_rules()?)?
        .build()?;
    let runtime = tenferro_ad::EagerRuntime::with_ad_context(&ad)?;
    let mut cpu = CpuEngine::serial();
    let spec = "lb,lrg->rbg";
    for (counts, terms) in [
        ([1_usize, 6, 1], [1e308_f64, -1e308, 1e308]),
        ([6, 1, 1], [-1e308, 1e308, 1e308]),
    ] {
        let rows = counts.iter().sum::<usize>();
        let mut vectors = Vec::with_capacity(rows);
        let mut matrices = Vec::with_capacity(rows);
        for (matrix, count) in counts.into_iter().enumerate() {
            vectors.extend(0..count);
            matrices.extend(std::iter::repeat_n(matrix, count));
        }
        vectors.extend(matrices);
        let samples = Samples::new([u32::from(b'b'), u32::from(b'g')], rows, vectors);
        let x = Tensor::from_vec_col_major([2, 6], vec![0.0_f64; 12])?;
        let mut matrix_data = vec![0.0_f64; 12];
        for (g, term) in terms.into_iter().enumerate() {
            matrix_data[4 * g] = term;
        }
        let a = Tensor::from_vec_col_major([2, 2, 3], matrix_data)?;
        let plan =
            SampledEinsumPlan::prepare(&[&x, &a], spec, &samples, &SampleOptions::default())?;
        runtime.with_eager_session(&mut cpu, |s| -> Result<(), Box<dyn std::error::Error>> {
            let x = s.variable_from(x)?;
            let a = s.constant_from(a)?;
            let seed = s.constant_from(Tensor::from_vec_col_major(
                [2, rows],
                vec![1.0_f64; 2 * rows],
            )?)?;
            let (_, stats) = plan.run_eager(s, &[&x, &a], super::EagerSchedule::Automatic)?;
            assert_eq!((stats.grouped_calls, stats.matrix_rows), (2, 3));
            let (generic, _) = plan.execute_eager_with_stats(s, &[&x, &a])?;
            let expect = s
                .vjp_optional(&generic, &x, &seed)?
                .expect("generic vector gradient");
            let expect_value = expect.value()?;
            let expected = expect_value.as_slice::<f64>()?;
            assert_eq!(expected[0], 1e308);
            let auto = plan.execute_eager(s, &[&x, &a])?;
            let one_shot = s.einsum_at(&[&x, &a], spec, &samples)?;
            for (name, output) in [("prepared", auto), ("one-shot", one_shot)] {
                let got = s
                    .vjp_optional(&output, &x, &seed)?
                    .expect("automatic vector gradient");
                let got_value = got.value()?;
                assert_eq!(
                    got_value.as_slice::<f64>()?,
                    expected,
                    "{name} with {counts:?}"
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
fn check_nonfinite_bucketed_vjp(infinite_operand: usize) -> Result<(), Box<dyn std::error::Error>> {
    let vectors = [7, 2, 0, 5, 1, 0, 4, 6, 3, 4, 5, 2, 3, 0, 2, 6, 1, 2];
    let matrices = [0, 2, 3, 0, 1, 0, 2, 0, 1, 0, 4, 1, 0, 1, 0, 2, 0, 2];
    let samples = Samples::new(
        [u32::from(b'b'), u32::from(b'g')],
        vectors.len(),
        vectors.into_iter().chain(matrices).collect::<Vec<_>>(),
    );
    let ad = tenferro_ad::AdContext::builder()
        .with_semantic_extension_rules(crate::semantic_ad_rules()?)?
        .build()?;
    let mut vector_data = vec![1.0_f64; 24 * 8];
    let mut matrix_data = vec![2.0_f64; 24 * 16 * 6];
    // Matrix 2 shares a width-four bucket and selects vectors 2, 4, and 6.
    // Its fourth lane exercises both directions of the padding transpose.
    if infinite_operand == 0 {
        vector_data[24 * 2] = f64::INFINITY;
    } else {
        matrix_data[24 * 16 * 2] = f64::INFINITY;
    }
    let x = Tensor::from_vec_col_major([24, 8], vector_data)?;
    let a = Tensor::from_vec_col_major([24, 16, 6], matrix_data)?;
    let plan = SampledEinsumPlan::prepare(
        &[&x, &a],
        "lb,lrg->rbg",
        &samples,
        &SampleOptions::default(),
    )?;
    let runtime = tenferro_ad::EagerRuntime::with_ad_context(&ad)?;
    let x = runtime.variable_from(x)?;
    let a = runtime.variable_from(a)?;
    runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
        let weights = session.constant_from(Tensor::from_vec_col_major(
            [16, 18],
            vec![1.0_f64; 16 * 18],
        )?)?;
        let (bucketed, stats) =
            plan.run_eager(session, &[&x, &a], super::EagerSchedule::Automatic)?;
        assert_eq!(
            (stats.grouped_calls, stats.matrix_rows, stats.chunks),
            (3, 5, 3)
        );
        let (generic, reported) = plan.execute_eager_with_stats(session, &[&x, &a])?;
        assert_eq!(reported.peak_elements, plan.report().eager_peak_elements);
        assert!(stats.peak_elements <= reported.peak_elements);
        assert!(
            bucketed.value()?.as_slice::<f64>()? == generic.value()?.as_slice::<f64>()?,
            "forward values with infinite operand {infinite_operand}"
        );
        for (operand, target) in [&x, &a].into_iter().enumerate() {
            let got = session
                .vjp_optional(&bucketed, target, &weights)?
                .expect("bucketed route produced a gradient");
            let want = session
                .vjp_optional(&generic, target, &weights)?
                .expect("reported route produced a gradient");
            let got = got.value()?.as_slice::<f64>()?;
            let want = want.value()?.as_slice::<f64>()?;
            assert_eq!(got.len(), want.len());
            if operand != infinite_operand {
                assert!(want.contains(&f64::INFINITY));
            }
            for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
                assert_eq!(
                    got, want,
                    "infinite operand {infinite_operand}, VJP {operand} at {i}"
                );
            }
        }
        Ok::<_, tenferro_ad::Error>(())
    })?;
    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn bucketed_padding_preserves_nonfinite_matrix_vjp() -> Result<(), Box<dyn std::error::Error>> {
    check_nonfinite_bucketed_vjp(0)
}

#[cfg(feature = "autodiff")]
#[test]
fn bucketed_padding_preserves_nonfinite_vector_vjp() -> Result<(), Box<dyn std::error::Error>> {
    check_nonfinite_bucketed_vjp(1)
}

#[cfg(feature = "autodiff")]
#[test]
fn packed_eager_nonfinite_vjp() -> Result<(), Box<dyn std::error::Error>> {
    let samples = Samples::new(
        [u32::from(b'b'), u32::from(b'g')],
        8,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 1, 1, 2, 2, 2],
    );
    let ad = tenferro_ad::AdContext::builder()
        .with_semantic_extension_rules(crate::semantic_ad_rules()?)?
        .build()?;
    for vector_has_inf in [true, false] {
        let mut vectors = vec![1.0_f64; 24 * 8];
        let mut matrices = vec![2.0_f64; 24 * 16 * 3];
        if vector_has_inf {
            vectors[72] = f64::INFINITY;
        } else {
            matrices[384] = f64::INFINITY;
        }
        let x = Tensor::from_vec_col_major([24, 8], vectors)?;
        let a = Tensor::from_vec_col_major([24, 16, 3], matrices)?;
        let plan = SampledEinsumPlan::prepare(
            &[&x, &a],
            "lb,lrg->rbg",
            &samples,
            &SampleOptions::default(),
        )?;
        let runtime = tenferro_ad::EagerRuntime::with_ad_context(&ad)?;
        let x = runtime.variable_from(x)?;
        let a = runtime.variable_from(a)?;
        runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
            let weights =
                s.constant_from(Tensor::from_vec_col_major([16, 8], vec![1.0_f64; 128])?)?;
            let (packed, stats) = plan.run_eager(s, &[&x, &a], super::EagerSchedule::Automatic)?;
            assert_eq!((stats.grouped_calls, stats.matrix_rows), (1, 0));
            let (generic, _) = plan.execute_eager_with_stats(s, &[&x, &a])?;
            assert_eq!(
                packed.value()?.as_slice::<f64>()?,
                generic.value()?.as_slice::<f64>()?
            );
            for (target, infinite_indices) in [
                (&x, if vector_has_inf { &[][..] } else { &[72][..] }),
                (
                    &a,
                    if vector_has_inf {
                        &[384, 408, 432][..]
                    } else {
                        &[][..]
                    },
                ),
            ] {
                let got = s.vjp_optional(&packed, target, &weights)?.unwrap();
                let want = s.vjp_optional(&generic, target, &weights)?.unwrap();
                let value = got.value()?;
                let got = value.as_slice::<f64>()?;
                for &index in infinite_indices {
                    assert_eq!(got[index], f64::INFINITY, "gradient at {index}");
                }
                assert_eq!(got, want.value()?.as_slice::<f64>()?);
            }
            Ok::<_, tenferro_ad::Error>(())
        })?;
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn packed_eager_fallbacks() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = tenferro_ad::EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let labels = [u32::from(b'b'), u32::from(b'g')];
    let spec = "lb,lrg->rbg";
    let default = SampleOptions::default();
    let tiny = SampleOptions::default()
        .max_chunk_elements(3)
        .outer_select_ratio(0.0);
    let repeated = repeated_matrices();
    let distinct = Samples::new(labels, 3, vec![0, 1, 2, 2, 0, 1]);
    // For L=R=1 these 15 packed slots fit the padding limit but holding
    // two adjacent temporaries would exceed the generic peak of 3*8.
    let over_peak = Samples::new(
        labels,
        8,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 1, 1, 2],
    );
    let x = Tensor::from_vec_col_major([24, 8], vec![1.0_f64; 24 * 8])?;
    let a = Tensor::from_vec_col_major([24, 16, 4], vec![2.0_f64; 24 * 16 * 4])?;
    let xf = Tensor::from_vec_col_major([24, 8], vec![1.0_f32; 24 * 8])?;
    let af = Tensor::from_vec_col_major([24, 16, 4], vec![2.0_f32; 24 * 16 * 4])?;
    let xs = Tensor::from_vec_col_major([1, 8], vec![1.0_f64; 8])?;
    let asmall = Tensor::from_vec_col_major([1, 1, 4], vec![2.0_f64; 4])?;
    for (inputs, spec, samples, options, pairs, chunks) in [
        ([&x, &a], spec, &repeated, &tiny, 8, 8),
        ([&xf, &af], spec, &repeated, &default, 8, 1),
        ([&x, &a], spec, &distinct, &default, 3, 1),
        ([&x, &a], "lb,lrg->lrbg", &repeated, &default, 8, 1),
        ([&xs, &asmall], spec, &over_peak, &default, 8, 1),
    ] {
        let plan = SampledEinsumPlan::prepare(&inputs, spec, samples, options)?;
        for instr in &plan.program.instrs {
            if let Instr::Pairs(step) = instr {
                assert!(
                    step.packed.is_none(),
                    "unexpected packed maps for {samples:?}"
                );
            }
        }
        runtime.with_eager_session(&mut engine, |s| {
            let x = s.constant_from(inputs[0].duplicate()?)?;
            let a = s.constant_from(inputs[1].duplicate()?)?;
            let (_, stats) = plan.run_eager(s, &[&x, &a], super::EagerSchedule::Automatic)?;
            assert_eq!((stats.grouped_calls, stats.matrix_rows), (0, pairs));
            assert_eq!(stats.chunks, chunks);
            let (_, public) = plan.execute_eager_with_stats(s, &[&x, &a])?;
            assert_eq!(public.peak_elements, plan.report().eager_peak_elements);
            assert_eq!(stats.peak_elements, public.peak_elements);
            assert_eq!(public.chunks, chunks);
            assert_eq!(public.gathered_rows, stats.gathered_rows);
            Ok::<_, tenferro_ad::Error>(())
        })?;
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn bucketed_eager_falls_back_above_generic_peak() -> Result<(), Box<dyn std::error::Error>> {
    use crate::sampled::packing::{choose, Packing};

    let x = Tensor::from_vec_col_major([2, 32], vec![1.0_f64; 64])?;
    let a = Tensor::from_vec_col_major([2, 1, 4], vec![2.0_f64; 8])?;
    let samples = Samples::new(
        [u32::from(b'b'), u32::from(b'g')],
        32,
        (0..32)
            .chain([0, 1, 1, 1, 2, 2, 2, 2])
            .chain(std::iter::repeat_n(3, 24))
            .collect::<Vec<_>>(),
    );
    let options = SampleOptions::default();
    let plan = SampledEinsumPlan::prepare(&[&x, &a], "lb,lrg->rbg", &samples, &options)?;
    let step = plan
        .program
        .instrs
        .iter()
        .find_map(|instr| match instr {
            Instr::Pairs(step) => Some(step),
            _ => None,
        })
        .expect("the skewed input has a pairs step");
    assert_eq!(step.chunks(), 1);
    let Some(Packing::Bucketed(rows)) = choose(
        &step.left_rows,
        &step.right_rows,
        32,
        4,
        options.max_chunk_elements / 2,
    ) else {
        panic!("the packed slots fit the cap before the peak check");
    };
    // The initial pair gather and pad can coexist. The governing peak of 173
    // elements is in the bucket loop with padded pairs and retained pieces.
    // The generic step holds 32 pairs of two vector, two matrix, and one
    // output element (160 elements).
    assert_eq!(rows.held(2, 2, 1), Some(173));
    assert!(step.packed.is_none());

    let runtime = tenferro_ad::EagerRuntime::new()?;
    runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
        let x = session.constant_from(x)?;
        let a = session.constant_from(a)?;
        let (value, stats) = plan.run_eager(session, &[&x, &a], super::EagerSchedule::Automatic)?;
        assert_eq!(
            (stats.grouped_calls, stats.matrix_rows, stats.chunks),
            (0, 32, 1)
        );
        assert_eq!(stats.peak_elements, plan.report().eager_peak_elements);
        assert_eq!(value.value()?.as_slice::<f64>()?, &[4.0; 32]);
        Ok::<_, tenferro_ad::Error>(())
    })?;
    Ok(())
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
