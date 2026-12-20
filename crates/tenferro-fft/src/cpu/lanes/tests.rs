use super::*;
use crate::FftPlanCache;
use num_complex::Complex64;
use tenferro_cpu::BufferPool;

#[test]
fn impulse_reference_covers_borrowed_and_consuming_lane_modes() {
    let impulse = [
        Complex64::new(1., 0.),
        Complex64::new(0., 0.),
        Complex64::new(0., 0.),
        Complex64::new(0., 0.),
    ];
    let real = [1., 0., 0., 0.];
    let mut plans = FftPlanCache::default();
    let mut buffers = BufferPool::new();
    for mode in 0..4 {
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let (input, shape, operation) = match mode {
                0 => (
                    Some(Input::Complex(&impulse[..])),
                    [4],
                    FftOperation::C2cForward,
                ),
                1 => (Some(Input::Real(&real[..])), [4], FftOperation::R2cFull),
                2 => (None, [4], FftOperation::C2cForward),
                _ => (Some(Input::Complex(&impulse[..3])), [3], FftOperation::C2r),
            };
            let mut output = impulse.map(MaybeUninit::new);
            // SAFETY: borrowed modes use disjoint arrays. Absent input uses
            // initialized Complex64 storage, shape-preserving c2c, identity
            // projection, and no other reference to the output allocation.
            unsafe {
                execute(
                    input,
                    &shape,
                    0,
                    4,
                    4,
                    operation,
                    norm,
                    &mut plans,
                    &mut buffers,
                    &mut output,
                    std::convert::identity,
                    Exec::serial(),
                )
                .unwrap();
            }
            // DFT of a unit impulse is all ones. The inverse DFT of a unit DC
            // coefficient is also constant, with the inverse normalization.
            let expected = match norm {
                FftNorm::Ortho => 0.5,
                FftNorm::Backward if mode == 3 => 0.25,
                FftNorm::Forward if mode != 3 => 0.25,
                _ => 1.0,
            };
            for value in output {
                // SAFETY: initialized before execution; successful execution
                // preserves initialization and overwrites the complete output.
                let value = unsafe { value.assume_init() };
                assert_eq!(
                    value,
                    Complex64::new(expected, 0.),
                    "mode={mode} norm={norm:?}"
                );
            }
        }
    }
}

#[test]
fn checked_lane_boundary_rejects_mismatched_spans_and_overflow_before_writes() {
    // A real pool: eight lanes fork over an eight-slot token.
    let pool = tenferro_cpu::Pool::builder().threads(8).build().unwrap();
    for (shape, input_len, output_len, valid) in [
        ([1, 2], 2, 2, true),
        ([1, 2], 1, 2, false),
        ([1, 2], 2, 1, false),
        ([usize::MAX, 2], 0, 0, false),
        ([0, 2], 0, 0, true),
    ] {
        let input = vec![Complex64::new(1., 0.); input_len];
        let mut output = vec![MaybeUninit::uninit(); output_len];
        let mut plans = FftPlanCache::default();
        let mut buffers = BufferPool::new();
        // SAFETY: Some(input) selects the disjoint borrowed-input path. The
        // kernel must reject invalid spans before any unchecked output access.
        let result = unsafe {
            execute(
                Some(Input::Complex(&input)),
                &shape,
                1,
                2,
                2,
                FftOperation::C2cForward,
                FftNorm::Backward,
                &mut plans,
                &mut buffers,
                &mut output,
                |value| value,
                Exec::new(&pool, 8).unwrap(),
            )
        };
        assert_eq!(
            result.is_ok(),
            valid,
            "shape={shape:?} input={input_len} output={output_len}"
        );
    }
}

#[test]
fn complex_lane_inverse_rejects_an_incomplete_initialized_spectrum() {
    let input = [Complex64::new(1., 0.)];
    let sentinel = Complex64::new(17., -2.);
    let mut output = [MaybeUninit::new(sentinel); 4];
    let mut plans = FftPlanCache::default();
    let mut buffers = BufferPool::new();
    // SAFETY: borrowed input/output are disjoint; malformed spectrum metadata
    // must be refused before any uninitialized mirror slot is inspected.
    let error = unsafe {
        execute(
            Some(Input::Complex(&input)),
            &[1],
            0,
            4,
            4,
            FftOperation::C2r,
            FftNorm::Backward,
            &mut plans,
            &mut buffers,
            &mut output,
            std::convert::identity,
            Exec::serial(),
        )
    }
    .unwrap_err();
    assert!(error.to_string().contains("spectrum"));
    for value in output {
        // SAFETY: destination started initialized, and validation precedes writes.
        assert_eq!(unsafe { value.assume_init() }, sentinel);
    }
}

#[test]
fn complex_lane_invalid_transform_lengths_preserve_destination() {
    let input = [Complex64::new(1., 0.); 4];
    let sentinel = Complex64::new(17., -2.);
    for (fft_len, out_axis_len) in [(0, 4), (4, 5)] {
        let mut output = [MaybeUninit::new(sentinel); 5];
        let mut plans = FftPlanCache::default();
        let mut buffers = BufferPool::new();
        // SAFETY: input/output are disjoint initialized spans. Invalid transform
        // lengths must be refused before creating scratch or writing output.
        let error = unsafe {
            execute(
                Some(Input::Complex(&input)),
                &[4],
                0,
                fft_len,
                out_axis_len,
                FftOperation::C2cForward,
                FftNorm::Backward,
                &mut plans,
                &mut buffers,
                &mut output[..out_axis_len],
                std::convert::identity,
                Exec::serial(),
            )
        }
        .unwrap_err();
        assert!(error.to_string().contains("transform lengths"));
        assert_eq!(plans.stats().entries, 0);
        assert!(buffers.is_empty());
        for value in output {
            // SAFETY: initialized before the call; refusal must precede writes.
            assert_eq!(unsafe { value.assume_init() }, sentinel);
        }
    }
}

#[test]
fn real_lane_span_validation_preserves_destination_and_execution_resources() {
    let real = [1.; 8];
    let spectrum = [Complex64::new(1., 0.); 6];
    let sentinel = Complex64::new(17., -2.);
    for (operation, input_len, output_len) in [
        (FftOperation::R2cOnesided, 7, 6),
        (FftOperation::R2cOnesided, 8, 5),
        (FftOperation::C2r, 5, 8),
        (FftOperation::C2r, 6, 7),
    ] {
        let (input, shape, out_axis_len) = if operation == FftOperation::C2r {
            (Input::Complex(&spectrum[..input_len]), [2, 3], 4)
        } else {
            (Input::Real(&real[..input_len]), [2, 4], 3)
        };
        let mut output = [MaybeUninit::new(sentinel); 8];
        let mut plans = FftPlanCache::default();
        let mut buffers = BufferPool::new();
        // SAFETY: initialized input/output storage is disjoint. The checked
        // span boundary must reject these mismatches before unchecked writes.
        let error = unsafe {
            execute_real(
                Some(input),
                &shape,
                1,
                4,
                out_axis_len,
                operation,
                FftNorm::Backward,
                &mut plans,
                &mut buffers,
                &mut output[..output_len],
                std::convert::identity,
                Exec::serial(),
            )
        }
        .unwrap_err();
        assert!(error.to_string().contains("buffer length"));
        assert_eq!(plans.stats().entries, 0);
        assert!(buffers.is_empty());
        for value in output {
            // SAFETY: initialized before the call; refusal must precede writes.
            assert_eq!(unsafe { value.assume_init() }, sentinel);
        }
    }
}

#[test]
fn empty_real_batches_do_not_touch_storage_or_create_plans() {
    let sentinel = Complex64::new(17., -2.);
    for operation in [
        FftOperation::R2cFull,
        FftOperation::R2cOnesided,
        FftOperation::C2r,
    ] {
        let (input, shape, out_axis_len) = match operation {
            FftOperation::C2r => (Input::Complex(&[]), [0, 3], 4),
            FftOperation::R2cOnesided => (Input::Real(&[]), [0, 4], 3),
            _ => (Input::Real(&[]), [0, 4], 4),
        };
        let mut output = [MaybeUninit::new(sentinel); 2];
        let mut plans = FftPlanCache::default();
        let mut buffers = BufferPool::new();
        // SAFETY: both logical spans are empty and match the zero-batch layout;
        // the nonempty initialized backing array guards the zero-write boundary.
        unsafe {
            execute_real(
                Some(input),
                &shape,
                1,
                4,
                out_axis_len,
                operation,
                FftNorm::Backward,
                &mut plans,
                &mut buffers,
                &mut output[1..1],
                std::convert::identity,
                Exec::serial(),
            )
        }
        .unwrap();
        assert_eq!(plans.stats().entries, 0);
        assert!(buffers.is_empty());
        for value in output {
            // SAFETY: initialized backing storage must survive an empty transform.
            assert_eq!(unsafe { value.assume_init() }, sentinel);
        }
    }
}

// Test-only provider fault: all operand/output spans remain valid, but realfft
// receives a plan for a different length and rejects it before payload writes.
#[derive(Default)]
struct WrongLengthRealPlans(FftPlanCache);

impl FftPlanProvider for WrongLengthRealPlans {
    fn plan_f32(&mut self, len: usize, forward: bool) -> std::sync::Arc<dyn rustfft::Fft<f32>> {
        self.0.plan_f32(len, forward)
    }

    fn plan_f64(&mut self, len: usize, forward: bool) -> std::sync::Arc<dyn rustfft::Fft<f64>> {
        self.0.plan_f64(len, forward)
    }

    fn real_plan_f32(&mut self, len: usize, forward: bool) -> RealPlan<f32> {
        self.0.real_plan_f32(len + 2, forward)
    }

    fn real_plan_f64(&mut self, len: usize, forward: bool) -> RealPlan<f64> {
        self.0.real_plan_f64(len + 2, forward)
    }
}

#[test]
fn real_plan_failure_recycles_both_slabs_after_serial_and_parallel_jobs() {
    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    for budget in [1, 4] {
        for operation in [FftOperation::R2cOnesided, FftOperation::C2r] {
            let fft_len = if budget == 1 { 8 } else { 8192 };
            let spectrum_len = fft_len / 2 + 1;
            let lanes = 9;
            let (input_axis_len, out_axis_len) = if operation == FftOperation::C2r {
                (spectrum_len, fft_len)
            } else {
                (fft_len, spectrum_len)
            };
            let real = vec![1.; lanes * input_axis_len];
            let spectrum = vec![Complex64::new(1., 0.); lanes * input_axis_len];
            let input = if operation == FftOperation::C2r {
                Input::Complex(&spectrum)
            } else {
                Input::Real(&real)
            };
            let mut plans = WrongLengthRealPlans::default();
            let scratch_len = match plans.real_plan_f64(fft_len, operation.is_forward()) {
                RealPlan::Forward(plan) => plan.get_scratch_len(),
                RealPlan::Inverse(plan) => plan.get_scratch_len(),
            };
            let mut buffers = BufferPool::new();
            let sentinel = Complex64::new(17., -2.);
            let mut output = vec![MaybeUninit::new(sentinel); lanes * out_axis_len];
            let exec = if budget == 1 {
                Exec::serial()
            } else {
                assert!(output.len() >= MIN_PARALLEL_ELEMENTS);
                Exec::new(&pool, budget).unwrap()
            };
            assert_eq!(exec.budget().get(), budget);
            // SAFETY: disjoint initialized spans match the lane coverage. Only
            // the provider is faulty; realfft checks its input length before
            // accessing payloads. This is not a user-error or rollback contract.
            let error = unsafe {
                execute_real(
                    Some(input),
                    &[lanes, input_axis_len],
                    1,
                    fft_len,
                    out_axis_len,
                    operation,
                    FftNorm::Backward,
                    &mut plans,
                    &mut buffers,
                    &mut output,
                    std::convert::identity,
                    exec,
                )
            }
            .unwrap_err();
            assert_eq!(error.kind(), tenferro_tensor::ErrorKind::RuntimeState);
            let diagnostic = error.to_string();
            let context = if operation == FftOperation::C2r {
                "complex-to-real plan rejected the lane buffers"
            } else {
                "real-to-complex plan rejected the lane buffers"
            };
            assert!(diagnostic.contains(context), "{diagnostic}");
            assert!(diagnostic.contains("Wrong length of input"), "{diagnostic}");
            for value in output {
                // SAFETY: initialized sentinel storage was never scattered into.
                assert_eq!(unsafe { value.assume_init() }, sentinel);
            }
            // Nine lanes over four jobs leave one empty job; all jobs must join
            // before both checked-out slabs are returned on the error path.
            let jobs = budget;
            assert_eq!(buffers.len(), 2);
            let recycled = buffers.stats();
            let real_slab = buffers.acquire_with_capacity::<f64>(jobs * fft_len);
            assert_eq!(buffers.len(), 1);
            assert_eq!(real_slab.len(), 0);
            assert!(real_slab.capacity() >= jobs * fft_len);
            let complex_slab =
                buffers.acquire_with_capacity::<Complex64>(jobs * (spectrum_len + scratch_len));
            assert_eq!(buffers.len(), 0);
            assert_eq!(complex_slab.len(), 0);
            assert!(complex_slab.capacity() >= jobs * (spectrum_len + scratch_len));
            f64::pool_release(&mut buffers, real_slab);
            Complex64::pool_release(&mut buffers, complex_slab);
            assert_eq!(buffers.stats(), recycled);
        }
    }
}

struct RecordingFft<T> {
    inner: std::sync::Arc<dyn rustfft::Fft<T>>,
    calls: std::sync::Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
}

impl<T: rustfft::FftNum> rustfft::Length for RecordingFft<T> {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<T: rustfft::FftNum> rustfft::Direction for RecordingFft<T> {
    fn fft_direction(&self) -> rustfft::FftDirection {
        self.inner.fft_direction()
    }
}

impl<T: rustfft::FftNum> rustfft::Fft<T> for RecordingFft<T> {
    fn process_with_scratch(&self, buffer: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        self.calls
            .lock()
            .unwrap()
            .push((buffer.as_ptr() as usize, buffer.len()));
        self.inner.process_with_scratch(buffer, scratch);
    }

    fn process_outofplace_with_scratch(
        &self,
        input: &mut [Complex<T>],
        output: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) {
        self.inner
            .process_outofplace_with_scratch(input, output, scratch);
    }

    fn process_immutable_with_scratch(
        &self,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) {
        self.inner
            .process_immutable_with_scratch(input, output, scratch);
    }

    fn get_inplace_scratch_len(&self) -> usize {
        self.inner.get_inplace_scratch_len()
    }

    fn get_outofplace_scratch_len(&self) -> usize {
        self.inner.get_outofplace_scratch_len()
    }

    fn get_immutable_scratch_len(&self) -> usize {
        self.inner.get_immutable_scratch_len()
    }
}

#[derive(Default)]
struct RecordingFftPlans {
    inner: FftPlanCache,
    calls: std::sync::Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
}

impl RecordingFftPlans {
    fn take_calls(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }
}

impl FftPlanProvider for RecordingFftPlans {
    fn plan_f32(&mut self, len: usize, forward: bool) -> std::sync::Arc<dyn rustfft::Fft<f32>> {
        std::sync::Arc::new(RecordingFft {
            inner: self.inner.plan_f32(len, forward),
            calls: std::sync::Arc::clone(&self.calls),
        })
    }

    fn plan_f64(&mut self, len: usize, forward: bool) -> std::sync::Arc<dyn rustfft::Fft<f64>> {
        std::sync::Arc::new(RecordingFft {
            inner: self.inner.plan_f64(len, forward),
            calls: std::sync::Arc::clone(&self.calls),
        })
    }

    fn real_plan_f32(&mut self, len: usize, forward: bool) -> RealPlan<f32> {
        self.inner.real_plan_f32(len, forward)
    }

    fn real_plan_f64(&mut self, len: usize, forward: bool) -> RealPlan<f64> {
        self.inner.real_plan_f64(len, forward)
    }
}

fn assert_calls_partition_caller_buffer<T>(
    calls: &[(usize, usize)],
    base_ptr: *const MaybeUninit<Complex<T>>,
    total_elems: usize,
    fft_len: usize,
    ctx: &str,
) {
    assert!(!calls.is_empty(), "{ctx}: expected at least one FFT call");
    let elem_bytes = std::mem::size_of::<Complex<T>>();
    let start = base_ptr as usize;
    let end = start + total_elems * elem_bytes;
    let mut ranges: Vec<(usize, usize)> = calls
        .iter()
        .map(|&(ptr, len)| {
            assert!(
                len >= fft_len && len.is_multiple_of(fft_len),
                "{ctx}: unexpected slice length {len} for fft_len {fft_len}"
            );
            assert!(
                ptr >= start && ptr + len * elem_bytes <= end,
                "{ctx}: FFT executed on non-caller buffer {ptr:#x}..{:#x} (caller {start:#x}..{end:#x})",
                ptr + len * elem_bytes
            );
            assert_eq!(
                (ptr - start) % (fft_len * elem_bytes),
                0,
                "{ctx}: call pointer not aligned to a lane boundary"
            );
            (ptr, ptr + len * elem_bytes)
        })
        .collect();
    ranges.sort_unstable();
    let mut cursor = start;
    for (lo, hi) in ranges {
        assert_eq!(
            lo, cursor,
            "{ctx}: caller buffer coverage gap or overlap at {cursor:#x} vs {lo:#x}"
        );
        cursor = hi;
    }
    assert_eq!(cursor, end, "{ctx}: caller buffer not completely covered");
}

#[test]
fn contiguous_c2c_output_runs_rustfft_on_the_destination() {
    fn check<T: CachedFftPlanScalar>(value: Complex<T>)
    where
        Complex<T>: PoolScalar,
    {
        let mut plans = RecordingFftPlans::default();
        let mut buffers = BufferPool::new();
        let cases = [
            ([1, 32, 16], 32, true),
            ([2, 32, 8], 32, false),
            ([1, 32, 16], 64, false),
        ];
        for (shape, fft_len, direct) in cases {
            let input = vec![value; shape.iter().product()];
            let mut output = vec![MaybeUninit::uninit(); shape[0] * fft_len * shape[2]];
            for op in [FftOperation::C2cForward, FftOperation::C2cInverse] {
                // SAFETY: source and destination are disjoint and the destination
                // covers every output of this out-of-place transform.
                unsafe {
                    execute(
                        Some(Input::Complex(&input)),
                        &shape,
                        1,
                        fft_len,
                        fft_len,
                        op,
                        FftNorm::Backward,
                        &mut plans,
                        &mut buffers,
                        &mut output,
                        ComplexIdentity,
                        Exec::serial(),
                    )
                    .unwrap();
                }
                let calls = plans.take_calls();
                let context = format!("C2C output {shape:?}, length {fft_len}, {op:?}");
                if direct {
                    assert_calls_partition_caller_buffer(
                        &calls,
                        output.as_ptr(),
                        output.len(),
                        fft_len,
                        &context,
                    );
                    assert!(
                        calls.iter().any(|&(_, len)| len > fft_len),
                        "{context}: no batched call"
                    );
                } else {
                    assert_eq!(calls.len(), shape[0] * shape[2], "{context}");
                    let start = output.as_ptr() as usize;
                    let end = start + output.len() * std::mem::size_of::<Complex<T>>();
                    assert!(
                        calls
                            .iter()
                            .all(|&(ptr, len)| len == fft_len && !(start..end).contains(&ptr)),
                        "{context}: expected one scratch call per lane"
                    );
                }
                assert!(
                    input.iter().all(|x| *x == value),
                    "{context}: source changed"
                );
            }
        }
    }

    check(Complex::new(2.0_f32, -1.0));
    check(Complex::new(2.0_f64, -1.0));
}

#[test]
fn contiguous_in_place_executes_directly_on_caller_lines_without_scratch_copies() {
    use num_complex::Complex32;

    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    let mut plans = RecordingFftPlans::default();

    // f32 issue #3087 shape [1, 32, 1024] axis 1 (serial & parallel) and
    // prime length [13, 8] axis 0, covering both directions and all norms.
    for (shape, axis, parallel) in [
        (&[1usize, 32, 1024][..], 1usize, false),
        (&[1, 32, 1024], 1, true),
        (&[13, 8], 0, false),
    ] {
        let fft_len = shape[axis];
        let total: usize = shape.iter().product();
        for operation in [FftOperation::C2cForward, FftOperation::C2cInverse] {
            for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
                let mut output: Vec<MaybeUninit<Complex32>> = (0..total)
                    .map(|i| {
                        MaybeUninit::new(Complex32::new((i % 17) as f32 * 0.25, (i % 7) as f32))
                    })
                    .collect();
                let mut buffers = BufferPool::new();
                let exec = if parallel {
                    Exec::new(&pool, 4).unwrap()
                } else {
                    Exec::serial()
                };
                // SAFETY: initialized Complex32 storage, shape-preserving C2C, identity projection.
                unsafe {
                    execute::<f32, Complex32>(
                        None,
                        shape,
                        axis,
                        fft_len,
                        fft_len,
                        operation,
                        norm,
                        &mut plans,
                        &mut buffers,
                        &mut output,
                        std::convert::identity,
                        exec,
                    )
                    .unwrap();
                }
                let calls = plans.take_calls();
                let ctx = format!(
                    "f32 shape={shape:?} axis={axis} parallel={parallel} {operation:?} {norm:?}"
                );
                assert_calls_partition_caller_buffer(&calls, output.as_ptr(), total, fft_len, &ctx);
                let scratch_len = plans
                    .plan_f32(fft_len, operation.is_forward())
                    .get_inplace_scratch_len();
                if scratch_len == 0 {
                    assert!(
                        buffers.is_empty(),
                        "{ctx}: direct path should not acquire pool buffers when vendor scratch is 0"
                    );
                }
            }
        }
    }

    // f64 contiguous check ([1, 32, 1024] axis 1, parallel).
    {
        let shape = [1usize, 32, 1024];
        let total = 32 * 1024;
        let mut output: Vec<MaybeUninit<Complex64>> = (0..total)
            .map(|i| MaybeUninit::new(Complex64::new((i % 13) as f64, (i % 5) as f64)))
            .collect();
        let mut buffers = BufferPool::new();
        // SAFETY: initialized Complex64 storage, shape-preserving C2C, identity projection.
        unsafe {
            execute::<f64, Complex64>(
                None,
                &shape,
                1,
                32,
                32,
                FftOperation::C2cInverse,
                FftNorm::Backward,
                &mut plans,
                &mut buffers,
                &mut output,
                std::convert::identity,
                Exec::new(&pool, 4).unwrap(),
            )
            .unwrap();
        }
        let calls = plans.take_calls();
        assert_calls_partition_caller_buffer(
            &calls,
            output.as_ptr(),
            total,
            32,
            "f64 [1, 32, 1024] axis=1 parallel inverse",
        );
    }

    // Negative control: strided axis (stride == 2) MUST still run on pooled scratch,
    // never directly on the caller's slice.
    {
        let shape = [2usize, 32, 8];
        let total: usize = shape.iter().product();
        let mut output: Vec<MaybeUninit<Complex32>> = (0..total)
            .map(|i| MaybeUninit::new(Complex32::new(i as f32, 0.0)))
            .collect();
        let mut buffers = BufferPool::new();
        // SAFETY: initialized Complex32 storage, shape-preserving C2C, identity projection.
        unsafe {
            execute::<f32, Complex32>(
                None,
                &shape,
                1,
                32,
                32,
                FftOperation::C2cForward,
                FftNorm::Backward,
                &mut plans,
                &mut buffers,
                &mut output,
                std::convert::identity,
                Exec::serial(),
            )
            .unwrap();
        }
        let calls = plans.take_calls();
        assert_eq!(calls.len(), 16, "strided control should execute 16 lanes");
        let start = output.as_ptr() as usize;
        let end = start + total * std::mem::size_of::<Complex32>();
        for (ptr, len) in calls {
            assert_eq!(len, 32);
            assert!(
                ptr < start || ptr >= end,
                "strided negative control unexpectedly executed inside caller buffer"
            );
        }
        assert!(
            !buffers.is_empty(),
            "strided path should retain its recycled pooled scratch"
        );
    }
}

#[test]
fn contiguous_in_place_matches_scratch_path_across_directions_norms_and_widths() {
    use num_complex::Complex32;

    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    let mut plans = FftPlanCache::default();
    let mut buffers = BufferPool::new();

    for (shape, axis, parallel) in [
        (&[1usize, 8][..], 0usize, false),
        (&[5, 8], 0, false),
        (&[1, 13, 8], 1, false),
        (&[1, 32, 1024], 1, false),
        (&[1, 32, 1024], 1, true),
        (&[37, 4], 0, false),
    ] {
        let fft_len = shape[axis];
        let total: usize = shape.iter().product();
        let input32: Vec<Complex32> = (0..total)
            .map(|i| {
                Complex32::new(
                    ((i * 7) % 19) as f32 / 4.0 - 2.0,
                    ((i * 11) % 13) as f32 / 5.0 - 1.0,
                )
            })
            .collect();
        let input64: Vec<Complex64> = input32
            .iter()
            .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
            .collect();

        for operation in [FftOperation::C2cForward, FftOperation::C2cInverse] {
            for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
                let exec = || {
                    if parallel {
                        Exec::new(&pool, 4).unwrap()
                    } else {
                        Exec::serial()
                    }
                };
                // f32 direct vs out-of-place scratch path
                let mut direct32: Vec<MaybeUninit<Complex32>> =
                    input32.iter().copied().map(MaybeUninit::new).collect();
                let mut scratch32 = vec![MaybeUninit::<Complex32>::uninit(); total];
                // SAFETY: initialized Complex32 storage for direct in-place; disjoint spans for scratch.
                unsafe {
                    execute::<f32, Complex32>(
                        None,
                        shape,
                        axis,
                        fft_len,
                        fft_len,
                        operation,
                        norm,
                        &mut plans,
                        &mut buffers,
                        &mut direct32,
                        std::convert::identity,
                        exec(),
                    )
                    .unwrap();
                    execute::<f32, Complex32>(
                        Some(Input::Complex(&input32)),
                        shape,
                        axis,
                        fft_len,
                        fft_len,
                        operation,
                        norm,
                        &mut plans,
                        &mut buffers,
                        &mut scratch32,
                        std::convert::identity,
                        exec(),
                    )
                    .unwrap();
                }
                for (i, (a, b)) in direct32.iter().zip(&scratch32).enumerate() {
                    // SAFETY: both transforms succeeded and wrote every element.
                    let (a, b) = unsafe { (a.assume_init(), b.assume_init()) };
                    assert!(
                        (a - b).norm() <= 1e-5 * (1.0 + b.norm()),
                        "f32 mismatch at {i} shape={shape:?} axis={axis} {operation:?} {norm:?}: {a} != {b}"
                    );
                }

                // f64 direct vs out-of-place scratch path
                let mut direct64: Vec<MaybeUninit<Complex64>> =
                    input64.iter().copied().map(MaybeUninit::new).collect();
                let mut scratch64 = vec![MaybeUninit::<Complex64>::uninit(); total];
                // SAFETY: initialized Complex64 storage for direct in-place; disjoint spans for scratch.
                unsafe {
                    execute::<f64, Complex64>(
                        None,
                        shape,
                        axis,
                        fft_len,
                        fft_len,
                        operation,
                        norm,
                        &mut plans,
                        &mut buffers,
                        &mut direct64,
                        std::convert::identity,
                        exec(),
                    )
                    .unwrap();
                    execute::<f64, Complex64>(
                        Some(Input::Complex(&input64)),
                        shape,
                        axis,
                        fft_len,
                        fft_len,
                        operation,
                        norm,
                        &mut plans,
                        &mut buffers,
                        &mut scratch64,
                        std::convert::identity,
                        exec(),
                    )
                    .unwrap();
                }
                for (i, (a, b)) in direct64.iter().zip(&scratch64).enumerate() {
                    // SAFETY: both transforms succeeded and wrote every element.
                    let (a, b) = unsafe { (a.assume_init(), b.assume_init()) };
                    assert!(
                        (a - b).norm() <= 1e-13 * (1.0 + b.norm()),
                        "f64 mismatch at {i} shape={shape:?} axis={axis} {operation:?} {norm:?}: {a} != {b}"
                    );
                }
            }
        }
    }
}
