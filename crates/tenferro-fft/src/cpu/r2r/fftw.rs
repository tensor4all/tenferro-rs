//! R2R (DCT/DST I–IV) and DHT lanes through an installed FFTW provider.
//!
//! Each lane is gathered into a pooled buffer of the transform length, run in
//! place through the cached `fftw_plan_r2r_1d` plan for its kind and length,
//! and scattered with the `R2rNorm` scale folded in. One plan serves both
//! `R2rNorm::None` and `R2rNorm::Inverse`. Planning failure is an error; there
//! is no RustFFT fallback.

use num_complex::Complex;

use super::super::lanes::{fftw_region, lane_parallelism, Input, JobSlots, Output};
use super::super::{zeroed_lane_scratch, BufferPool, LaneLayout, PoolScalar};
use crate::cache::{CachedFftPlanScalar, FftPlanProvider};
use crate::FftOperation;
use tenferro_cpu::threadteam::Exec;

#[allow(clippy::too_many_arguments)]
/// Execute validated R2R/DHT lanes with FFTW.
///
/// # Safety
/// `output` covers exactly `layout.output_len` elements, disjoint from
/// `input`, and `layout` was validated for `input`, the axis and `fft_len`.
/// The provider in `plans` must be FFTW (`plans.fftw()` is `Some`).
pub(super) unsafe fn execute<T, O>(
    input: &Input<'_, T>,
    layout: &LaneLayout,
    fft_len: usize,
    copy_len: usize,
    operation: FftOperation,
    scale: T,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    out: &Output<'_, O>,
    pack_real: &(impl Fn(T) -> O + Sync),
    pack_complex: &(impl Fn(Complex<T>) -> O + Sync),
    mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar + PoolScalar,
    O: Send,
{
    let (stride, in_block, out_block, lanes, output_len) = (
        layout.stride,
        layout.in_block,
        layout.out_block,
        layout.lanes,
        layout.output_len,
    );
    let (jobs, threaded) = lane_parallelism(plans, lanes, output_len, &exec);
    let Some((provider, cache)) = plans.fftw() else {
        return Err(tenferro_tensor::Error::Internal(
            "FFTW R2R lanes require an installed FFTW provider".into(),
        ));
    };
    let plan = fftw_region(threaded, exec.reborrow(), || {
        provider.plan::<T>(cache, fft_len, operation, threaded)
    })?;
    let op_name = crate::fft_op_name(operation);
    let is_complex = matches!(input, Input::Complex(_));
    // One lane buffer, plus a staged real part for complex input.
    let job_len = if is_complex { 2 * fft_len } else { fft_len };
    let total = super::checked_mul(op_name, "parallel FFTW lanes", jobs, job_len)?;
    let mut storage = zeroed_lane_scratch::<T>(buffers, total);
    let per_job = lanes.div_ceil(jobs);
    let scaled = |value: T| {
        if scale == T::one() {
            value
        } else {
            value * scale
        }
    };

    let run = |job: usize, storage: &mut [T]| {
        let (lane, re_stage) = storage.split_at_mut(fft_len);
        let start = job * per_job;
        let end = start.saturating_add(per_job).min(lanes);
        if start >= end {
            return;
        }
        let mut outer_index = start / stride;
        let mut inner = start % stride;
        let mut input_base = outer_index * in_block + inner;
        let mut output_base = outer_index * out_block + inner;
        for _ in start..end {
            let gather = |lane: &mut [T], sample: &dyn Fn(usize) -> T| {
                for (j, slot) in lane.iter_mut().enumerate().take(copy_len) {
                    *slot = sample(input_base + j * stride);
                }
                lane[copy_len..].fill(T::zero());
            };
            match input {
                Input::Real(values) => {
                    gather(lane, &|i| values[i]);
                    plan.r2r(lane);
                    for (value, offset) in lane.iter().zip((output_base..).step_by(stride)) {
                        // SAFETY: each lane owns indices `output_base + k * stride`.
                        unsafe { out.write(offset, pack_real(scaled(*value))) };
                    }
                }
                Input::Complex(values) => {
                    // Componentwise: the real part first, staged, then the imaginary part.
                    gather(lane, &|i| values[i].re);
                    plan.r2r(lane);
                    for (slot, value) in re_stage.iter_mut().zip(lane.iter()) {
                        *slot = scaled(*value);
                    }
                    gather(lane, &|i| values[i].im);
                    plan.r2r(lane);
                    for ((re, im), offset) in re_stage
                        .iter()
                        .zip(lane.iter())
                        .zip((output_base..).step_by(stride))
                    {
                        // SAFETY: each lane owns indices `output_base + k * stride`.
                        unsafe { out.write(offset, pack_complex(Complex::new(*re, scaled(*im)))) };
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
    };

    if jobs == 1 {
        fftw_region(threaded, exec, || run(0, &mut storage));
    } else {
        let slots = JobSlots(storage.as_mut_ptr());
        exec.fork(jobs, |job, _child| {
            // SAFETY: each job owns a disjoint `job_len` range of the pooled slab.
            run(job, unsafe { slots.slice(job * job_len, job_len) });
        });
    }
    T::pool_release(buffers, storage);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
/// Execute validated in-place R2R/DHT lanes with FFTW.
///
/// Contiguous real lanes (`stride == 1`) and length-1 real lanes run
/// `fftw_execute_r2r` directly on the caller's slice with no pooled scratch.
/// Length-1 complex lanes use a 1-element stack buffer so no capacity-1
/// buffer is checked out from `BufferPool`. Strided real lanes and length >= 2
/// complex lanes use one pooled lane buffer of length `fft_len` per job.
/// Planning completes before any element of `data` is written.
pub(super) fn execute_in_place<T>(
    data: super::InPlaceBuffer<'_, T>,
    layout: &LaneLayout,
    fft_len: usize,
    operation: FftOperation,
    scale: T,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar + PoolScalar,
{
    let (stride, block, lanes, output_len) = (
        layout.stride,
        layout.in_block,
        layout.lanes,
        layout.output_len,
    );
    let (jobs, threaded) = lane_parallelism(plans, lanes, output_len, &exec);
    let Some((provider, cache)) = plans.fftw() else {
        return Err(tenferro_tensor::Error::Internal(
            "FFTW R2R lanes require an installed FFTW provider".into(),
        ));
    };
    let plan = fftw_region(threaded, exec.reborrow(), || {
        provider.plan::<T>(cache, fft_len, operation, threaded)
    })?;
    let op_name = crate::fft_op_name(operation);
    let per_job = lanes.div_ceil(jobs);
    let scaled = |value: T| {
        if scale == T::one() {
            value
        } else {
            value * scale
        }
    };

    match data {
        super::InPlaceBuffer::Real(values) if stride == 1 || fft_len == 1 => {
            let run_slice = |slice: &mut [T]| {
                for lane in slice.chunks_exact_mut(fft_len) {
                    plan.r2r(lane);
                    if scale != T::one() {
                        for value in lane.iter_mut() {
                            *value = *value * scale;
                        }
                    }
                }
            };
            if jobs == 1 {
                fftw_region(threaded, exec, || run_slice(values));
            } else {
                let slots = JobSlots(values.as_mut_ptr());
                exec.fork(jobs, |job, _child| {
                    let start = job * per_job;
                    let end = start.saturating_add(per_job).min(lanes);
                    if start >= end {
                        return;
                    }
                    // SAFETY: distinct jobs own disjoint lane ranges
                    // `[start * fft_len .. end * fft_len)` inside `values`.
                    run_slice(unsafe { slots.slice(start * fft_len, (end - start) * fft_len) });
                });
            }
            Ok(())
        }
        super::InPlaceBuffer::Real(values) => {
            let total = super::checked_mul(op_name, "parallel FFTW lanes", jobs, fft_len)?;
            let mut storage = buffers.acquire_zeroed::<T>(total);
            let data_slots = JobSlots(values.as_mut_ptr());
            let run = |job: usize, lane: &mut [T]| {
                let start = job * per_job;
                let end = start.saturating_add(per_job).min(lanes);
                if start >= end {
                    return;
                }
                let mut outer_index = start / stride;
                let mut inner = start % stride;
                let mut base = outer_index * block + inner;
                for _ in start..end {
                    for (slot, offset) in lane.iter_mut().zip((base..).step_by(stride)) {
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        *slot = unsafe { *data_slots.at(offset) };
                    }
                    plan.r2r(lane);
                    for (&value, offset) in lane.iter().zip((base..).step_by(stride)) {
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        unsafe { *data_slots.at(offset) = scaled(value) };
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
            };
            if jobs == 1 {
                fftw_region(threaded, exec, || run(0, &mut storage));
            } else {
                let scratch_slots = JobSlots(storage.as_mut_ptr());
                exec.fork(jobs, |job, _child| {
                    // SAFETY: each job owns a disjoint `fft_len` range of the pooled slab.
                    run(job, unsafe { scratch_slots.slice(job * fft_len, fft_len) });
                });
            }
            T::pool_release(buffers, storage);
            Ok(())
        }
        super::InPlaceBuffer::Complex(values) if fft_len == 1 => {
            let run_slice = |slice: &mut [Complex<T>]| {
                let mut buf = [T::zero(); 1];
                for value in slice.iter_mut() {
                    buf[0] = value.re;
                    plan.r2r(&mut buf);
                    value.re = scaled(buf[0]);
                    buf[0] = value.im;
                    plan.r2r(&mut buf);
                    value.im = scaled(buf[0]);
                }
            };
            if jobs == 1 {
                fftw_region(threaded, exec, || run_slice(values));
            } else {
                let slots = JobSlots(values.as_mut_ptr());
                exec.fork(jobs, |job, _child| {
                    let start = job * per_job;
                    let end = start.saturating_add(per_job).min(lanes);
                    if start >= end {
                        return;
                    }
                    // SAFETY: distinct jobs own disjoint ranges `[start .. end)` inside `values`.
                    run_slice(unsafe { slots.slice(start, end - start) });
                });
            }
            Ok(())
        }
        super::InPlaceBuffer::Complex(values) => {
            let total = super::checked_mul(op_name, "parallel FFTW lanes", jobs, fft_len)?;
            let mut storage = buffers.acquire_zeroed::<T>(total);
            let data_slots = JobSlots(values.as_mut_ptr());
            let run = |job: usize, lane: &mut [T]| {
                let start = job * per_job;
                let end = start.saturating_add(per_job).min(lanes);
                if start >= end {
                    return;
                }
                let mut outer_index = start / stride;
                let mut inner = start % stride;
                let mut base = outer_index * block + inner;
                for _ in start..end {
                    for (slot, offset) in lane.iter_mut().zip((base..).step_by(stride)) {
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        *slot = unsafe { (*data_slots.at(offset)).re };
                    }
                    plan.r2r(lane);
                    for (&value, offset) in lane.iter().zip((base..).step_by(stride)) {
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        unsafe { (*data_slots.at(offset)).re = scaled(value) };
                    }
                    for (slot, offset) in lane.iter_mut().zip((base..).step_by(stride)) {
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        *slot = unsafe { (*data_slots.at(offset)).im };
                    }
                    plan.r2r(lane);
                    for (&value, offset) in lane.iter().zip((base..).step_by(stride)) {
                        // SAFETY: each lane owns indices `base + k * stride`; all lanes are disjoint.
                        unsafe { (*data_slots.at(offset)).im = scaled(value) };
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
            };
            if jobs == 1 {
                fftw_region(threaded, exec, || run(0, &mut storage));
            } else {
                let scratch_slots = JobSlots(storage.as_mut_ptr());
                exec.fork(jobs, |job, _child| {
                    // SAFETY: each job owns a disjoint `fft_len` range of the pooled slab.
                    run(job, unsafe { scratch_slots.slice(job * fft_len, fft_len) });
                });
            }
            T::pool_release(buffers, storage);
            Ok(())
        }
    }
}
