//! CPU real-to-real (DCT/DST I–IV) and discrete Hartley (DHT) lane kernels.
//!
//! Algorithms follow FFTW's unnormalized definitions via symmetric/antisymmetric
//! real-FFT embeddings of length `2(n - 1)` (`DctI`), `2(n + 1)` (`DstI`),
//! `4n` (types II and III), `8n` (types IV), and `n` (`Dht`), using cached
//! `realfft` plans and pooled per-job scratch from `CpuEngine`'s `BufferPool`.
//! With an installed FFTW provider, each lane runs FFTW's own `fftw_plan_r2r_1d`
//! plan instead (`r2r/fftw.rs`), with no RustFFT fallback.
//!
//! Provenance: adapted from `tensor4all/pencil-rs` (`1f3f1647`,
//! `crates/pencil-fft/src/r2r.rs` and `crates/pencil-fft/src/dht.rs`),
//! contributed under `MIT OR Apache-2.0`.

use std::marker::PhantomData;
use std::mem::MaybeUninit;

use super::{BufferPool, PoolScalar};
use num_complex::Complex;
use num_traits::{Float, FromPrimitive, Zero};
use tenferro_cpu::threadteam::Exec;

#[cfg(feature = "fftw")]
mod fftw;
#[cfg(test)]
mod tests;

use super::lanes::{Input, JobSlots, Output, MIN_PARALLEL_ELEMENTS};
use super::{checked_mul, LaneLayout};
use crate::cache::{cached_real_plan, CachedFftPlanScalar, FftPlanProvider, RealPlan};
use crate::{fft_op_name, FftOperation, R2rKind, R2rNorm};

/// Checked real-FFT embedding length for an R2R or DHT transform of length `n`.
pub(crate) fn embedding_len(operation: FftOperation, n: usize) -> tenferro_tensor::Result<usize> {
    let op = fft_op_name(operation);
    let min = operation.min_len();
    if n < min {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "transform length",
            if min == 2 {
                "DctI requires transform length >= 2"
            } else {
                "must be positive"
            },
        ));
    }
    let len = match operation {
        FftOperation::R2r(R2rKind::DctI) => (n - 1).checked_mul(2),
        FftOperation::R2r(R2rKind::DstI) => n.checked_add(1).and_then(|m| m.checked_mul(2)),
        FftOperation::R2r(R2rKind::DctII | R2rKind::DctIII | R2rKind::DstII | R2rKind::DstIII) => {
            n.checked_mul(4)
        }
        FftOperation::R2r(R2rKind::DctIV | R2rKind::DstIV) => n.checked_mul(8),
        FftOperation::Dht => Some(n),
        _ => {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                "operation",
                "expected R2R or DHT operation",
            ));
        }
    };
    len.ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(
            op,
            "transform length",
            format!("R2R/DHT embedding length overflows usize for n = {n}"),
        )
    })
}

/// Checked FFTW logical DFT length `L` used by `R2rNorm::Inverse`.
pub(crate) fn logical_dft_len(operation: FftOperation, n: usize) -> tenferro_tensor::Result<usize> {
    let op = fft_op_name(operation);
    let len = match operation {
        FftOperation::R2r(kind) => kind.checked_logical_dft_len(n),
        FftOperation::Dht => (n >= 1).then_some(n),
        _ => None,
    };
    len.ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(
            op,
            "transform length",
            if matches!(operation, FftOperation::R2r(R2rKind::DctI)) && n < 2 {
                "DctI requires transform length >= 2".to_string()
            } else if n == 0 {
                "must be positive".to_string()
            } else {
                format!("logical DFT length overflows usize for n = {n}")
            },
        )
    })
}

fn r2r_scale<T: Float + FromPrimitive>(
    operation: FftOperation,
    norm: R2rNorm,
    n: usize,
) -> tenferro_tensor::Result<T> {
    match norm {
        R2rNorm::None => Ok(T::one()),
        R2rNorm::Inverse => {
            let logical = logical_dft_len(operation, n)?;
            if logical == 1 {
                return Ok(T::one());
            }
            let len = T::from_usize(logical).ok_or_else(|| {
                tenferro_tensor::Error::invalid_argument(
                    fft_op_name(operation),
                    "logical DFT length",
                    format!("{logical} cannot be represented as scalar"),
                )
            })?;
            Ok(T::one() / len)
        }
    }
}

/// Populate the real-FFT embedding buffer `buf` from `sample(j)` for `j in 0..copy_len`
/// (with zero-padding for `copy_len..n`).
#[inline]
fn fill_embedding<T: Float + Zero>(
    operation: FftOperation,
    n: usize,
    copy_len: usize,
    buf: &mut [T],
    mut sample: impl FnMut(usize) -> T,
) {
    match operation {
        FftOperation::R2r(R2rKind::DctI) => {
            let m = 2 * (n - 1);
            // Zero slots beyond copy_len (and their mirrors).
            for j in 0..n {
                let x = if j < copy_len { sample(j) } else { T::zero() };
                buf[j] = x;
                if j > 0 && j + 1 < n {
                    buf[m - j] = x;
                }
            }
        }
        FftOperation::R2r(R2rKind::DstI) => {
            let m = 2 * (n + 1);
            buf[0] = T::zero();
            buf[n + 1] = T::zero();
            for j in 0..n {
                let x = if j < copy_len { sample(j) } else { T::zero() };
                buf[j + 1] = x;
                buf[m - 1 - j] = -x;
            }
        }
        FftOperation::R2r(R2rKind::DctII) => {
            let m = 4 * n;
            buf.fill(T::zero());
            for j in 0..copy_len {
                let x = sample(j);
                buf[2 * j + 1] = x;
                buf[m - 1 - 2 * j] = x;
            }
        }
        FftOperation::R2r(R2rKind::DstII) => {
            let m = 4 * n;
            buf.fill(T::zero());
            for j in 0..copy_len {
                let x = sample(j);
                buf[2 * j + 1] = x;
                buf[m - 1 - 2 * j] = -x;
            }
        }
        FftOperation::R2r(R2rKind::DctIII) => {
            let m = 4 * n;
            buf.fill(T::zero());
            if copy_len > 0 {
                buf[0] = sample(0);
            }
            for j in 1..copy_len {
                let x = sample(j);
                buf[j] = x;
                buf[m - j] = x;
            }
        }
        FftOperation::R2r(R2rKind::DstIII) => {
            let m = 4 * n;
            buf.fill(T::zero());
            let pair_end = copy_len.min(n - 1);
            for j in 0..pair_end {
                let x = sample(j);
                buf[j + 1] = x;
                buf[m - 1 - j] = -x;
            }
            if copy_len == n {
                buf[n] = sample(n - 1);
            }
        }
        FftOperation::R2r(R2rKind::DctIV) => {
            let m = 8 * n;
            buf.fill(T::zero());
            for j in 0..copy_len {
                let x = sample(j);
                buf[2 * j + 1] = x;
                buf[m - 1 - 2 * j] = x;
            }
        }
        FftOperation::R2r(R2rKind::DstIV) => {
            let m = 8 * n;
            buf.fill(T::zero());
            for j in 0..copy_len {
                let x = sample(j);
                buf[2 * j + 1] = x;
                buf[m - 1 - 2 * j] = -x;
            }
        }
        FftOperation::Dht => {
            for (j, slot) in buf.iter_mut().enumerate().take(copy_len) {
                *slot = sample(j);
            }
            buf[copy_len..n].fill(T::zero());
        }
        _ => {}
    }
}

/// Extract output index `k` (`0..n`) from the one-sided `realfft` spectrum.
#[inline]
fn extract_from_spectrum<T: Float>(
    operation: FftOperation,
    n: usize,
    spectrum: &[Complex<T>],
    k: usize,
) -> T {
    match operation {
        FftOperation::R2r(R2rKind::DctI | R2rKind::DctII) => spectrum[k].re,
        FftOperation::R2r(R2rKind::DctIII | R2rKind::DctIV) => spectrum[2 * k + 1].re,
        FftOperation::R2r(R2rKind::DstI | R2rKind::DstII) => -spectrum[k + 1].im,
        FftOperation::R2r(R2rKind::DstIII | R2rKind::DstIV) => -spectrum[2 * k + 1].im,
        FftOperation::Dht => {
            if k == 0 {
                spectrum[0].re
            } else if k <= n / 2 {
                spectrum[k].re - spectrum[k].im
            } else {
                let mirror = n - k;
                spectrum[mirror].re + spectrum[mirror].im
            }
        }
        _ => T::zero(),
    }
}

#[allow(clippy::too_many_arguments)]
/// Execute a validated 1D R2R (DCT/DST I–IV) or DHT along `axis`.
///
/// # Safety
/// The caller proves `input` and `output` are disjoint, have valid lane
/// coverage matching `in_shape`, `axis`, and `fft_len`, and `O` matches
/// `T` (for `Input::Real`) or `Complex<T>` (for `Input::Complex`).
pub(super) unsafe fn execute_r2r<T, O>(
    input: Input<'_, T>,
    in_shape: &[usize],
    axis: usize,
    fft_len: usize,
    operation: FftOperation,
    norm: R2rNorm,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    output: &mut [MaybeUninit<O>],
    pack_real: impl Fn(T) -> O + Sync,
    pack_complex: impl Fn(Complex<T>) -> O + Sync,
    #[cfg_attr(not(feature = "fftw"), allow(unused_mut))] mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar + PoolScalar,
    O: Send,
    Complex<T>: PoolScalar,
{
    let op_name = fft_op_name(operation);
    let emb_len = embedding_len(operation, fft_len)?;
    let scale = r2r_scale::<T>(operation, norm, fft_len)?;

    let LaneLayout {
        stride,
        in_block,
        out_block,
        lanes,
        input_len,
        output_len,
    } = LaneLayout::new(in_shape, axis, fft_len)?;
    let in_len = in_shape[axis];
    let input_actual = match &input {
        Input::Complex(values) => values.len(),
        Input::Real(values) => values.len(),
    };
    if input_actual != input_len || output.len() != output_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            op_name,
            "buffer length",
            "FFT buffers do not match validated lane coverage",
        ));
    }
    if lanes == 0 {
        return Ok(());
    }

    let is_complex = matches!(input, Input::Complex(_));
    let copy_len = in_len.min(fft_len);
    let out = Output {
        pointer: output.as_mut_ptr(),
        _borrow: PhantomData,
    };

    // Exact bit-preserving path for length-1 DHT (preserves -0.0 and NaN bits).
    if operation == FftOperation::Dht && fft_len == 1 {
        let mut outer_index = 0usize;
        let mut inner = 0usize;
        let mut input_base = 0usize;
        let mut output_base = 0usize;
        for _ in 0..lanes {
            match &input {
                Input::Real(values) => {
                    let v = if copy_len == 1 {
                        values[input_base]
                    } else {
                        T::zero()
                    };
                    // SAFETY: each lane owns `output_base`; all lanes are disjoint.
                    unsafe { out.write(output_base, pack_real(v)) };
                }
                Input::Complex(values) => {
                    let v = if copy_len == 1 {
                        values[input_base]
                    } else {
                        Complex::zero()
                    };
                    // SAFETY: each lane owns `output_base`; all lanes are disjoint.
                    unsafe { out.write(output_base, pack_complex(v)) };
                }
            }
            inner += 1;
            if inner == stride {
                inner = 0;
                outer_index += 1;
                input_base = outer_index * in_block;
                output_base = outer_index * out_block;
            } else {
                input_base += 1;
                output_base += 1;
            }
        }
        return Ok(());
    }

    #[cfg(feature = "fftw")]
    if plans.fftw().is_some() {
        let layout = LaneLayout {
            stride,
            in_block,
            out_block,
            lanes,
            input_len,
            output_len,
        };
        // SAFETY: `out` covers the validated `output_len` lane domain, which
        // this function's caller proved disjoint from `input`.
        return unsafe {
            fftw::execute(
                &input,
                &layout,
                fft_len,
                copy_len,
                operation,
                scale,
                plans,
                buffers,
                &out,
                &pack_real,
                &pack_complex,
                exec.reborrow(),
            )
        };
    }

    let plan = match cached_real_plan::<T, _>(plans, emb_len, true) {
        RealPlan::Forward(plan) => plan,
        RealPlan::Inverse(_) => {
            return Err(tenferro_tensor::Error::Internal(
                "forward real FFT plan cache returned an inverse plan".into(),
            ));
        }
    };

    let budget = exec.budget().get();
    let jobs = if output_len < MIN_PARALLEL_ELEMENTS {
        1
    } else {
        budget.min(lanes)
    };
    let per_job = lanes.div_ceil(jobs);

    let spectrum_len = emb_len / 2 + 1;
    let scratch_len = plan.get_scratch_len();
    let re_stage_len = if is_complex { fft_len } else { 0 };
    let real_job_len = emb_len.checked_add(re_stage_len).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(op_name, "real lane length", "overflows usize")
    })?;
    let complex_job_len = spectrum_len.checked_add(scratch_len).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(op_name, "scratch length", "overflows usize")
    })?;
    let real_total = checked_mul(op_name, "parallel real lanes", jobs, real_job_len)?;
    let complex_total = checked_mul(op_name, "parallel complex lanes", jobs, complex_job_len)?;

    let mut real_lanes = buffers.acquire_zeroed::<T>(real_total);
    let mut complex_lanes = buffers.acquire_zeroed::<Complex<T>>(complex_total);

    let forward = |input: &mut [T], output: &mut [Complex<T>], scratch: &mut [Complex<T>]| {
        plan.process_with_scratch(input, output, scratch)
            .map_err(|error| {
                tenferro_tensor::Error::runtime_state(
                    op_name,
                    format!("R2R/DHT real-FFT plan rejected the lane buffers: {error}"),
                )
            })
    };

    let run = |job: usize,
               real_storage: &mut [T],
               complex_storage: &mut [Complex<T>]|
     -> tenferro_tensor::Result<()> {
        let (emb_buf, re_stage) = real_storage.split_at_mut(emb_len);
        let (spectrum, scratch) = complex_storage.split_at_mut(spectrum_len);
        let start = job * per_job;
        let end = start.saturating_add(per_job).min(lanes);
        if start >= end {
            return Ok(());
        }
        let mut outer_index = start / stride;
        let mut inner = start % stride;
        let mut input_base = outer_index * in_block + inner;
        let mut output_base = outer_index * out_block + inner;
        for _ in start..end {
            match &input {
                Input::Real(values) => {
                    fill_embedding(operation, fft_len, copy_len, emb_buf, |j| {
                        values[input_base + j * stride]
                    });
                    forward(emb_buf, spectrum, scratch)?;
                    for (k, offset) in (0..fft_len).zip((output_base..).step_by(stride)) {
                        let raw = extract_from_spectrum(operation, fft_len, spectrum, k);
                        let val = if scale == T::one() { raw } else { raw * scale };
                        // SAFETY: each lane owns indices `output_base + k * stride`.
                        unsafe {
                            out.write(offset, pack_real(val));
                        }
                    }
                }
                Input::Complex(values) => {
                    // Componentwise: transform real part first, staging scaled results.
                    fill_embedding(operation, fft_len, copy_len, emb_buf, |j| {
                        values[input_base + j * stride].re
                    });
                    forward(emb_buf, spectrum, scratch)?;
                    for (k, slot) in re_stage.iter_mut().enumerate() {
                        let raw = extract_from_spectrum(operation, fft_len, spectrum, k);
                        *slot = if scale == T::one() { raw } else { raw * scale };
                    }
                    // Transform imaginary part and scatter combined Complex<T>.
                    fill_embedding(operation, fft_len, copy_len, emb_buf, |j| {
                        values[input_base + j * stride].im
                    });
                    forward(emb_buf, spectrum, scratch)?;
                    for ((k, &re_val), offset) in re_stage
                        .iter()
                        .enumerate()
                        .zip((output_base..).step_by(stride))
                    {
                        let raw_im = extract_from_spectrum(operation, fft_len, spectrum, k);
                        let im_val = if scale == T::one() {
                            raw_im
                        } else {
                            raw_im * scale
                        };
                        // SAFETY: each lane owns indices `output_base + k * stride`.
                        unsafe {
                            out.write(offset, pack_complex(Complex::new(re_val, im_val)));
                        }
                    }
                }
            }
            inner += 1;
            if inner == stride {
                inner = 0;
                outer_index += 1;
                input_base = outer_index * in_block;
                output_base = outer_index * out_block;
            } else {
                input_base += 1;
                output_base += 1;
            }
        }
        Ok(())
    };

    let result = if jobs == 1 {
        run(0, &mut real_lanes, &mut complex_lanes)
    } else {
        let real_slots = JobSlots(real_lanes.as_mut_ptr());
        let complex_slots = JobSlots(complex_lanes.as_mut_ptr());
        let first_error = std::sync::Mutex::new(None);
        exec.fork(jobs, |job, _child| {
            // SAFETY: each job owns a disjoint range of each pooled slab.
            let outcome = run(
                job,
                unsafe { real_slots.slice(job * real_job_len, real_job_len) },
                unsafe { complex_slots.slice(job * complex_job_len, complex_job_len) },
            );
            if let Err(error) = outcome {
                first_error
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_or_insert(error);
            }
        });
        match first_error
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    };
    T::pool_release(buffers, real_lanes);
    Complex::<T>::pool_release(buffers, complex_lanes);
    result
}

/// Exclusive mutable lane storage for an in-place R2R or DHT transform.
pub(super) enum InPlaceBuffer<'a, T> {
    Real(&'a mut [T]),
    Complex(&'a mut [Complex<T>]),
}

enum InPlaceSlots<T> {
    Real(JobSlots<T>),
    Complex(JobSlots<Complex<T>>),
}

#[allow(clippy::too_many_arguments)]
/// Execute a validated shape-preserving 1D R2R (DCT/DST I–IV) or DHT in place
/// along `axis`.
pub(super) fn execute_r2r_in_place<T>(
    data: InPlaceBuffer<'_, T>,
    shape: &[usize],
    axis: usize,
    operation: FftOperation,
    norm: R2rNorm,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    #[cfg_attr(not(feature = "fftw"), allow(unused_mut))] mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar + PoolScalar,
    Complex<T>: PoolScalar,
{
    let op_name = fft_op_name(operation);
    let fft_len = shape[axis];
    let emb_len = embedding_len(operation, fft_len)?;
    let scale = r2r_scale::<T>(operation, norm, fft_len)?;

    let layout = LaneLayout::new(shape, axis, fft_len)?;
    let actual_len = match &data {
        InPlaceBuffer::Real(values) => values.len(),
        InPlaceBuffer::Complex(values) => values.len(),
    };
    if actual_len != layout.output_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            op_name,
            "buffer length",
            "FFT buffer does not match validated lane coverage",
        ));
    }
    if layout.lanes == 0 {
        return Ok(());
    }

    // Exact bit-preserving fast path for length-1 DHT (preserves -0.0 and NaN bits).
    if operation == FftOperation::Dht && fft_len == 1 {
        return Ok(());
    }

    #[cfg(feature = "fftw")]
    if plans.fftw().is_some() {
        return fftw::execute_in_place(
            data,
            &layout,
            fft_len,
            operation,
            scale,
            plans,
            buffers,
            exec.reborrow(),
        );
    }

    let plan = match cached_real_plan::<T, _>(plans, emb_len, true) {
        RealPlan::Forward(plan) => plan,
        RealPlan::Inverse(_) => {
            return Err(tenferro_tensor::Error::Internal(
                "forward real FFT plan cache returned an inverse plan".into(),
            ));
        }
    };

    let (stride, block, lanes, output_len) = (
        layout.stride,
        layout.in_block,
        layout.lanes,
        layout.output_len,
    );
    let budget = exec.budget().get();
    let jobs = if output_len < MIN_PARALLEL_ELEMENTS {
        1
    } else {
        budget.min(lanes)
    };
    let per_job = lanes.div_ceil(jobs);

    let spectrum_len = emb_len / 2 + 1;
    let scratch_len = plan.get_scratch_len();
    let complex_job_len = spectrum_len.checked_add(scratch_len).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(op_name, "scratch length", "overflows usize")
    })?;
    let real_total = checked_mul(op_name, "parallel real lanes", jobs, emb_len)?;
    let complex_total = checked_mul(op_name, "parallel complex lanes", jobs, complex_job_len)?;

    let mut real_lanes = buffers.acquire_zeroed::<T>(real_total);
    let mut complex_lanes = buffers.acquire_zeroed::<Complex<T>>(complex_total);

    let data_slots = match data {
        InPlaceBuffer::Real(values) => InPlaceSlots::Real(JobSlots(values.as_mut_ptr())),
        InPlaceBuffer::Complex(values) => InPlaceSlots::Complex(JobSlots(values.as_mut_ptr())),
    };

    let forward = |input: &mut [T], output: &mut [Complex<T>], scratch: &mut [Complex<T>]| {
        plan.process_with_scratch(input, output, scratch)
            .map_err(|error| {
                tenferro_tensor::Error::runtime_state(
                    op_name,
                    format!("R2R/DHT real-FFT plan rejected the lane buffers: {error}"),
                )
            })
    };

    let run = |job: usize,
               emb_buf: &mut [T],
               complex_storage: &mut [Complex<T>]|
     -> tenferro_tensor::Result<()> {
        let (spectrum, scratch) = complex_storage.split_at_mut(spectrum_len);
        let start = job * per_job;
        let end = start.saturating_add(per_job).min(lanes);
        if start >= end {
            return Ok(());
        }
        let mut outer_index = start / stride;
        let mut inner = start % stride;
        let mut base = outer_index * block + inner;
        for _ in start..end {
            match &data_slots {
                InPlaceSlots::Real(slots) => {
                    fill_embedding(operation, fft_len, fft_len, emb_buf, |j| {
                        // SAFETY: each lane owns indices `base + j * stride`; all lanes are disjoint.
                        unsafe { *slots.at(base + j * stride) }
                    });
                    forward(emb_buf, spectrum, scratch)?;
                    for (k, offset) in (0..fft_len).zip((base..).step_by(stride)) {
                        let raw = extract_from_spectrum(operation, fft_len, spectrum, k);
                        let val = if scale == T::one() { raw } else { raw * scale };
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        unsafe { *slots.at(offset) = val };
                    }
                }
                InPlaceSlots::Complex(slots) => {
                    fill_embedding(operation, fft_len, fft_len, emb_buf, |j| {
                        // SAFETY: each lane owns indices `base + j * stride`; all lanes are disjoint.
                        unsafe { (*slots.at(base + j * stride)).re }
                    });
                    forward(emb_buf, spectrum, scratch)?;
                    for (k, offset) in (0..fft_len).zip((base..).step_by(stride)) {
                        let raw = extract_from_spectrum(operation, fft_len, spectrum, k);
                        let val = if scale == T::one() { raw } else { raw * scale };
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        unsafe { (*slots.at(offset)).re = val };
                    }
                    fill_embedding(operation, fft_len, fft_len, emb_buf, |j| {
                        // SAFETY: each lane owns indices `base + j * stride`; all lanes are disjoint.
                        unsafe { (*slots.at(base + j * stride)).im }
                    });
                    forward(emb_buf, spectrum, scratch)?;
                    for (k, offset) in (0..fft_len).zip((base..).step_by(stride)) {
                        let raw = extract_from_spectrum(operation, fft_len, spectrum, k);
                        let val = if scale == T::one() { raw } else { raw * scale };
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        unsafe { (*slots.at(offset)).im = val };
                    }
                }
            }
            inner += 1;
            if inner == stride {
                inner = 0;
                outer_index += 1;
                base = outer_index * block;
            } else {
                base += 1;
            }
        }
        Ok(())
    };

    let result = if jobs == 1 {
        run(0, &mut real_lanes, &mut complex_lanes)
    } else {
        let real_slots = JobSlots(real_lanes.as_mut_ptr());
        let complex_slots = JobSlots(complex_lanes.as_mut_ptr());
        let first_error = std::sync::Mutex::new(None);
        exec.fork(jobs, |job, _child| {
            // SAFETY: each job owns a disjoint range of each pooled slab.
            let outcome = run(
                job,
                unsafe { real_slots.slice(job * emb_len, emb_len) },
                unsafe { complex_slots.slice(job * complex_job_len, complex_job_len) },
            );
            if let Err(error) = outcome {
                first_error
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_or_insert(error);
            }
        });
        match first_error
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    };
    T::pool_release(buffers, real_lanes);
    Complex::<T>::pool_release(buffers, complex_lanes);
    result
}
