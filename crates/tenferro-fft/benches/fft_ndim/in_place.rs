//! Warm, unnormalized, column-major 3-D transforms on independent batch members.
//! Compare with RustFFT process_with_scratch on one line at a time.
use criterion::{black_box, BatchSize, Criterion};
use num_complex::Complex64;
use rustfft::{Fft, FftDirection, FftPlanner};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftnOptions};
use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};

fn direct(
    data: &mut [Complex64],
    plan: &dyn Fft<f64>,
    line: &mut [Complex64],
    scratch: &mut [Complex64],
) {
    let n = plan.len();
    for row in data.chunks_exact_mut(n) {
        plan.process_with_scratch(row, scratch);
    }
    for stride in [n, n * n] {
        for block in data.chunks_exact_mut(stride * n) {
            for start in 0..stride {
                for (v, &x) in line.iter_mut().zip(block[start..].iter().step_by(stride)) {
                    *v = x;
                }
                plan.process_with_scratch(line, scratch);
                for (x, &v) in block[start..].iter_mut().step_by(stride).zip(line.iter()) {
                    *x = v;
                }
            }
        }
    }
}

pub(super) fn bench_batched(c: &mut Criterion) {
    let mut group = c.benchmark_group("fft_ndim/in_place_c64");
    let mut engine = CpuEngine::serial();
    assert_eq!(engine.num_threads(), 1);
    let mut planner = FftPlanner::new();
    for (direction, norm) in [
        (FftDirection::Forward, FftNorm::Backward),
        (FftDirection::Inverse, FftNorm::Forward),
    ] {
        let plan = planner.plan_fft(24, direction);
        let mut scratch = vec![Complex64::default(); plan.get_inplace_scratch_len()];
        let mut line = [Complex64::default(); 24];
        let options = FftnOptions::default().axes(vec![0, 1, 2]).norm(norm);
        let mut executor = FftExecutor::default();
        let mut tf = |data: &mut [Complex64]| {
            let view =
                TypedTensorViewMut::from_slice([24, 24, 24, 35], [1, 24, 576, 13824], 0, data)
                    .unwrap();
            let write = TypedTensorWrite::from_view(view).into_tensor_write();
            match direction {
                FftDirection::Forward => executor.fftn_in_place(write, &options, &mut engine),
                FftDirection::Inverse => executor.ifftn_in_place(write, &options, &mut engine),
            }
            .unwrap();
        };
        let mut rustfft =
            |data: &mut [Complex64]| direct(data, plan.as_ref(), &mut line, &mut scratch);
        let seed = super::grid_values(24 * 24 * 24 * 35);
        let mut expected = seed.clone();
        let mut actual = seed.clone();
        rustfft(&mut expected);
        tf(&mut actual);
        assert!(actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()));
        for (label, transform) in [
            ("rustfft", &mut rustfft as &mut dyn FnMut(&mut [Complex64])),
            ("tenferro", &mut tf),
        ] {
            group.bench_function(format!("{direction:?}/{label}/24x24x24x35"), |b| {
                b.iter_batched_ref(
                    || seed.clone(),
                    |data| transform(black_box(data)),
                    BatchSize::PerIteration,
                )
            });
        }
    }
    group.finish();
}
