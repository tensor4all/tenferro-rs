//! CPU FFT lane execution over disjoint output index sets.
#[cfg(test)]
mod tests;
use super::{lane_scratch, scale_for, zeroed_lane_scratch, LaneLayout};
use crate::cache::{
    cached_fft_plan, cached_real_plan, CachedFftPlanScalar, FftPlanProvider, RealPlan,
};
use crate::{FftNorm, FftOperation};
use num_complex::Complex;
use num_traits::Zero;
use std::{marker::PhantomData, mem::MaybeUninit};
use tenferro_cpu::threadteam::Exec;
use tenferro_cpu::{BufferPool, PoolScalar};

/// Disjoint per-job lane buffers, shared by the forked jobs.
///
/// `Exec::fork` runs job `i` exactly once, so job `i` is the only code that
/// touches element `i`; that is what makes the unchecked per-job access sound.
pub(super) struct JobSlots<T>(pub(super) *mut T);
// SAFETY: each job index runs exactly once under `Exec::fork`, so jobs access
// distinct elements; the fork joins before the owning slice is used again.
unsafe impl<T: Send> Send for JobSlots<T> {}
// SAFETY: as above, shared access is only used for the disjoint elements.
unsafe impl<T: Send> Sync for JobSlots<T> {}
impl<T> JobSlots<T> {
    /// # Safety
    /// The requested range must be in bounds and exclusive to this job.
    #[allow(clippy::mut_from_ref)]
    // INVARIANT: fork assigns each disjoint range to exactly one job.
    pub(super) unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        // SAFETY: the caller proves range bounds and exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }

    /// # Safety
    /// `index` must be in bounds and exclusive to this job.
    pub(super) unsafe fn at(&self, index: usize) -> *mut T {
        // SAFETY: the caller proves index bounds and exclusive access.
        unsafe { self.0.add(index) }
    }
}

pub(super) enum Input<'a, T> {
    Complex(&'a [Complex<T>]),
    Real(&'a [T]),
}

pub(super) struct Output<'a, T> {
    pub(super) pointer: *mut MaybeUninit<T>,
    pub(super) _borrow: PhantomData<&'a mut [MaybeUninit<T>]>,
}
// SAFETY: execute partitions the complete lane domain among jobs. Distinct lanes
// write disjoint indices, and the scoped parallel iterator joins before return.
unsafe impl<T: Send> Send for Output<'_, T> {}
// SAFETY: shared access is used only for the disjoint writes proven above.
unsafe impl<T: Send> Sync for Output<'_, T> {}
impl<T> Output<'_, T> {
    unsafe fn read_complex<U>(&self, index: usize) -> Complex<U> {
        // SAFETY: the in-place caller proves T=Complex<U>, initialized storage,
        // and that this bounded index belongs exclusively to the current lane.
        unsafe { self.pointer.cast::<Complex<U>>().add(index).read() }
    }

    pub(super) unsafe fn write(&self, index: usize, value: T) {
        // SAFETY: the caller proves index is in the output span and uniquely
        // assigned to its lane for the duration of this scoped execution.
        unsafe {
            self.pointer.add(index).write(MaybeUninit::new(value));
        }
    }
}

// FFT work includes gather/scatter and the transform, unlike elementwise maps.
// Below this grain spawning jobs costs more than the representative small FFTs.
pub(super) const MIN_PARALLEL_ELEMENTS: usize = 32 * 1024;

// L1-friendly working set (in complex elements) for scaling contiguous
// RustFFT batches and packing adjacent strided lines in place.
const IN_PLACE_BLOCK_ELEMENTS: usize = 2048;

/// Lane jobs for one transform, and whether each lane runs a threaded FFTW plan.
///
/// A threaded FFTW provider parallelizes within one lane. Lane jobs take
/// precedence when they can occupy the whole engine budget; otherwise a single
/// job runs threaded plans. The two kinds of threads never nest. A one-slot
/// token of a team (a share of a forked operation) runs single-threaded plans:
/// its budget allows no parallelism, and its thread may be placed on one CPU.
pub(super) fn lane_parallelism(
    _plans: &mut (impl FftPlanProvider + ?Sized),
    lanes: usize,
    output_len: usize,
    exec: &Exec<'_>,
) -> (usize, bool) {
    #[cfg(feature = "fftw")]
    let threaded = _plans
        .fftw()
        .is_some_and(|(provider, _)| provider.threaded());
    #[cfg(not(feature = "fftw"))]
    let threaded = false;
    let threaded = threaded && !(exec.is_serial() && exec.carries_team());
    let budget = exec.budget().get();
    let lane_jobs = if output_len < MIN_PARALLEL_ELEMENTS {
        1
    } else {
        budget.min(lanes)
    };
    if threaded && (lane_jobs == 1 || lanes < budget) {
        (1, true)
    } else {
        (lane_jobs, false)
    }
}

/// Run `f`, which plans or executes FFTW plans, so that threads FFTW starts
/// are not confined to one CPU.
///
/// FFTW starts its worker threads from the thread that plans or executes, and
/// they keep that thread's CPU mask for the rest of the process. A placed team
/// leader or member runs on one CPU, so threaded FFTW work with a team token
/// goes through [`Exec::external`], which runs it in the pool on a worker that
/// restored its own mask. A serial token runs it inline: a `Serial` engine
/// places nothing, so its calling thread keeps the caller's own mask, and
/// [`lane_parallelism`] gives a team's one-slot token no threaded plans.
/// Single-threaded plans start no FFTW threads and run inline.
#[cfg(feature = "fftw")]
pub(super) fn fftw_region<R: Send>(
    threaded: bool,
    exec: Exec<'_>,
    f: impl FnOnce() -> R + Send,
) -> R {
    if threaded {
        exec.external(|_| f())
    } else {
        f()
    }
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: these arguments are validated FFT metadata and the two borrowed
// buffers; no public configurable operation descriptor is duplicated here.
/// # Safety
/// For absent input (in-place), O must be Complex<T>, the output must initially contain valid
/// complex values, and the operation must be shape-preserving c2c with identity
/// projection. Out-of-place variants have no additional unsafe preconditions.
pub(super) unsafe fn execute<T, O>(
    input: Option<Input<'_, T>>,
    in_shape: &[usize],
    axis: usize,
    fft_len: usize,
    out_axis_len: usize,
    operation: FftOperation,
    norm: FftNorm,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    output: &mut [MaybeUninit<O>],
    project: impl Fn(Complex<T>) -> O + Sync,
    #[cfg_attr(not(feature = "fftw"), allow(unused_mut))] mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar,
    O: Send,
    Complex<T>: PoolScalar,
{
    let LaneLayout {
        stride,
        in_block,
        out_block,
        lanes,
        input_len,
        output_len,
    } = LaneLayout::new(in_shape, axis, out_axis_len)?;
    if fft_len == 0 || out_axis_len > fft_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "transform lengths",
            "FFT length must be positive and cover the output lane",
        ));
    }
    let in_len = in_shape[axis];
    if operation == FftOperation::C2r {
        // Mirror reads must stay inside the gathered initialized spectrum.
        crate::validate_c2r_spectrum_len(in_len, fft_len)?;
    }

    let input_actual = match &input {
        Some(Input::Complex(x)) => x.len(),
        Some(Input::Real(x)) => x.len(),
        None => output.len(),
    };
    if input_actual != input_len || output.len() != output_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "buffer length",
            "FFT buffers do not match validated lane coverage",
        ));
    }
    if lanes == 0 {
        return Ok(());
    }
    #[cfg_attr(not(feature = "fftw"), allow(unused_variables))]
    let (jobs, fftw_threads) = lane_parallelism(plans, lanes, output_len, &exec);
    // Every lane here is a full complex transform, including the mirrored
    // spectrum of `C2r`, so FFTW needs a c2c plan in the operation's direction.
    #[cfg(feature = "fftw")]
    let fftw_operation = if operation.is_forward() {
        FftOperation::C2cForward
    } else {
        FftOperation::C2cInverse
    };
    #[cfg(feature = "fftw")]
    let fftw = plans
        .fftw()
        .map(|(provider, cache)| {
            fftw_region(fftw_threads, exec.reborrow(), || {
                provider.plan::<T>(cache, fft_len, fftw_operation, fftw_threads)
            })
        })
        .transpose()?;
    #[cfg(feature = "fftw")]
    let plan = fftw
        .is_none()
        .then(|| cached_fft_plan::<T, _>(plans, fft_len, operation.is_forward()));
    #[cfg(not(feature = "fftw"))]
    let plan = Some(cached_fft_plan::<T, _>(
        plans,
        fft_len,
        operation.is_forward(),
    ));
    let scale = scale_for::<T>(norm, operation.is_forward(), fft_len)?;
    let scratch_len = plan
        .as_ref()
        .map_or(0, |plan| plan.get_inplace_scratch_len());
    if input.is_none()
        && stride == 1
        && in_len == fft_len
        && out_axis_len == fft_len
        && matches!(
            operation,
            FftOperation::C2cForward | FftOperation::C2cInverse
        )
    {
        debug_assert_eq!(std::mem::size_of::<O>(), std::mem::size_of::<Complex<T>>());
        debug_assert_eq!(
            std::mem::align_of::<O>(),
            std::mem::align_of::<Complex<T>>()
        );
        // SAFETY: `input.is_none()` upholds `execute`'s in-place precondition:
        // `O` is `Complex<T>`, `output` is an exclusive borrow of initialized
        // `Complex<T>` storage, and `project` is the identity on shape-preserving C2C.
        let values = unsafe {
            std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<T>>(), output.len())
        };
        return execute_in_place_contiguous(
            values,
            lanes,
            fft_len,
            scale,
            jobs,
            lanes.div_ceil(jobs),
            scratch_len,
            plan.as_deref(),
            #[cfg(feature = "fftw")]
            fftw.as_deref(),
            #[cfg(feature = "fftw")]
            fftw_threads,
            buffers,
            exec,
        );
    }
    let out = Output {
        pointer: output.as_mut_ptr(),
        _borrow: PhantomData,
    };
    // Adjacent strided lines share cache lines. Pack pairs when they fit in
    // the same block and the existing cache-sized working-set bound. Keep
    // at least one pair per job and never pack the whole grid.
    let pair_plan = plan.as_deref().filter(|_| {
        input.is_none()
            && scale == T::one()
            && stride.is_multiple_of(2)
            && fft_len <= IN_PLACE_BLOCK_ELEMENTS / 2
            && lanes > 2
            && lanes / 2 >= jobs
    });
    let width = if pair_plan.is_some() { 2 } else { 1 };
    // INVARIANT: width two is bounded above and divides both stride and lanes.
    let lane_len = width * fft_len;
    let groups = lanes / width;
    let groups_per_block = stride / width;
    let per_job = groups.div_ceil(jobs);
    let job_len = lane_len.checked_add(scratch_len).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument("fft", "scratch length", "overflows usize")
    })?;
    let total_len = super::checked_mul("fft", "parallel scratch", jobs, job_len)?;
    // Both lane and vendor scratch storage are reused as one slab, avoiding
    // per-job metadata allocations even when the engine changes job count.
    let mut storage = lane_scratch::<Complex<T>>(buffers, total_len);
    // SAFETY: capacity covers total_len; MaybeUninit exposes no uninitialized
    // Complex values, and the owning Vec stays length zero until recycled.
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(
            storage.as_mut_ptr().cast::<MaybeUninit<Complex<T>>>(),
            total_len,
        )
    };
    let run = |job: usize, storage: &mut [MaybeUninit<Complex<T>>]| {
        let (lane_storage, scratch_storage) = storage.split_at_mut(lane_len);
        scratch_storage.fill(MaybeUninit::new(Complex::zero()));
        // SAFETY: every vendor scratch element was initialized immediately above.
        let scratch = unsafe {
            std::slice::from_raw_parts_mut(
                scratch_storage.as_mut_ptr().cast::<Complex<T>>(),
                scratch_len,
            )
        };
        let start = job * per_job;
        let end = start.saturating_add(per_job).min(groups);
        if start >= end {
            return;
        }
        // INVARIANT: nonzero lanes and the width check give at least one
        // group per block. Job boundaries may fall inside a block.
        let mut outer_index = start / groups_per_block;
        let mut inner = (start % groups_per_block) * width;
        if let Some(plan) = pair_plan {
            for _ in start..end {
                let base = outer_index * in_block + inner;
                let offsets = (base..).step_by(stride);
                let (a, b) = lane_storage.split_at_mut(fft_len);
                for ((x, y), i) in a.iter_mut().zip(b).zip(offsets.clone()) {
                    // SAFETY: the even stride keeps both lines in this block.
                    // Jobs own disjoint pairs of initialized in-place C2C lines.
                    unsafe {
                        x.write(out.read_complex::<T>(i));
                        y.write(out.read_complex::<T>(i + 1));
                    }
                }
                // SAFETY: the gather filled both complete lines.
                let lines = unsafe { lane_storage.assume_init_mut() };
                plan.process_with_scratch(lines, scratch);
                let (a, b) = lines.split_at(fft_len);
                for ((&x, &y), i) in a.iter().zip(b).zip(offsets) {
                    // SAFETY: scatter writes only the pair gathered above.
                    unsafe {
                        out.write(i, project(x));
                        out.write(i + 1, project(y));
                    }
                }
                inner += 2;
                if inner == stride {
                    inner = 0;
                    outer_index += 1;
                }
            }
            return;
        }
        let mut input_base = outer_index * in_block + inner;
        let mut output_base = outer_index * out_block + inner;
        let copy_len = in_len.min(fft_len);
        for _ in start..end {
            match &input {
                None => {
                    for (slot, offset) in lane_storage
                        .iter_mut()
                        .zip((input_base..).step_by(stride))
                        .take(copy_len)
                    {
                        // SAFETY: the in-place caller proves O=Complex<T> and
                        // initialized input. Jobs read/write only their own lane;
                        // gather completes before that lane is overwritten.
                        slot.write(unsafe { out.read_complex::<T>(offset) });
                    }
                }
                Some(Input::Complex(values)) => {
                    for (slot, offset) in lane_storage
                        .iter_mut()
                        .zip((input_base..).step_by(stride))
                        .take(copy_len)
                    {
                        slot.write(values[offset]);
                    }
                }
                Some(Input::Real(values)) => {
                    for (slot, offset) in lane_storage
                        .iter_mut()
                        .zip((input_base..).step_by(stride))
                        .take(copy_len)
                    {
                        slot.write(Complex::new(values[offset], T::zero()));
                    }
                }
            }
            if operation == FftOperation::C2r {
                for k in copy_len..fft_len {
                    // SAFETY: the spectrum prefix is gathered above; later
                    // mirrored indices refer only to that initialized prefix.
                    let mirrored = unsafe { lane_storage[fft_len - k].assume_init() }.conj();
                    lane_storage[k].write(mirrored);
                }
            } else {
                // INVARIANT: only missing input positions are padding; the
                // gathered slots were written above, including real-input
                // imaginary parts.
                lane_storage[copy_len..].fill(MaybeUninit::new(Complex::zero()));
            }
            // SAFETY: gather plus padding/mirroring initialized the entire lane.
            let lane = unsafe {
                std::slice::from_raw_parts_mut(
                    lane_storage.as_mut_ptr().cast::<Complex<T>>(),
                    fft_len,
                )
            };
            if let Some(plan) = &plan {
                plan.process_with_scratch(lane, scratch);
            }
            #[cfg(feature = "fftw")]
            if let Some(plan) = &fftw {
                plan.complex(lane);
            }
            // Dispatch before the scatter loop. Selecting per element can emit
            // an unconditional complex multiply and a mask even for unit scale.
            let values = &lane[..out_axis_len];
            let offsets = (output_base..).step_by(stride);
            let write = |offset, value| {
                // SAFETY: each lane owns base + k*stride, k < out_axis_len.
                // Unique (outer_index, inner) pairs tile the checked output.
                unsafe { out.write(offset, project(value)) };
            };
            if scale == T::one() {
                for (&value, offset) in values.iter().zip(offsets) {
                    write(offset, value);
                }
            } else {
                for (&value, offset) in values.iter().zip(offsets) {
                    write(offset, value * scale);
                }
            }
            inner += 1;
            if inner == stride {
                inner = 0;
                outer_index += 1;
                // INVARIANT: advancing after the last lane reaches at most
                // the checked input/output length, never a dereferenced offset.
                input_base = outer_index * in_block;
                output_base = outer_index * out_block;
            } else {
                input_base += 1;
                output_base += 1;
            }
        }
    };
    if jobs == 1 {
        #[cfg(feature = "fftw")]
        fftw_region(fftw_threads, exec, || run(0, uninit));
        #[cfg(not(feature = "fftw"))]
        run(0, uninit);
    } else {
        let slots = JobSlots(uninit.as_mut_ptr());
        exec.fork(jobs, |job, _child| {
            // SAFETY: job < jobs, and the checked slab has jobs disjoint job_len ranges.
            run(job, unsafe { slots.slice(job * job_len, job_len) });
        });
    }
    Complex::<T>::pool_release(buffers, storage);
    Ok(())
}

/// Execute a shape-preserving in-place C2C transform directly on contiguous
/// (unit-stride) caller lines without per-lane gather/scatter scratch copies.
#[allow(clippy::too_many_arguments)]
// INVARIANT: validated contiguous in-place C2C metadata and borrowed execution
// resources already split out by `execute`.
fn execute_in_place_contiguous<T>(
    values: &mut [Complex<T>],
    lanes: usize,
    fft_len: usize,
    scale: T,
    jobs: usize,
    per_job: usize,
    scratch_len: usize,
    plan: Option<&dyn rustfft::Fft<T>>,
    #[cfg(feature = "fftw")] fftw: Option<&crate::fftw::LanePlan<T>>,
    #[cfg(feature = "fftw")] fftw_threads: bool,
    buffers: &mut BufferPool,
    exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar,
    Complex<T>: PoolScalar,
{
    debug_assert_eq!(values.len(), lanes * fft_len);
    let total_scratch = super::checked_mul("fft", "parallel scratch", jobs, scratch_len)?;
    let mut storage =
        (total_scratch > 0).then(|| lane_scratch::<Complex<T>>(buffers, total_scratch));
    let run_slice = |job_values: &mut [Complex<T>], scratch: &mut [Complex<T>]| {
        debug_assert!(!job_values.is_empty() && job_values.len().is_multiple_of(fft_len));
        if let Some(plan) = plan {
            if scale == T::one() {
                plan.process_with_scratch(job_values, scratch);
            } else {
                let block_len = (IN_PLACE_BLOCK_ELEMENTS / fft_len).max(1) * fft_len;
                for block in job_values.chunks_mut(block_len) {
                    plan.process_with_scratch(block, scratch);
                    for value in block.iter_mut() {
                        *value = *value * scale;
                    }
                }
            }
        }
        #[cfg(feature = "fftw")]
        if let Some(plan) = fftw {
            for lane in job_values.chunks_exact_mut(fft_len) {
                plan.complex(lane);
                if scale != T::one() {
                    for value in lane.iter_mut() {
                        *value = *value * scale;
                    }
                }
            }
        }
    };
    if jobs == 1 {
        let mut run_serial = |values: &mut [Complex<T>]| {
            if let Some(storage) = storage.as_mut() {
                // SAFETY: capacity covers scratch_len; MaybeUninit exposes no
                // uninitialized Complex values, and the owning Vec stays length
                // zero until recycled.
                let scratch_storage = unsafe {
                    std::slice::from_raw_parts_mut(
                        storage.as_mut_ptr().cast::<MaybeUninit<Complex<T>>>(),
                        scratch_len,
                    )
                };
                scratch_storage.fill(MaybeUninit::new(Complex::zero()));
                // SAFETY: every vendor scratch element was initialized immediately above.
                let scratch = unsafe {
                    std::slice::from_raw_parts_mut(
                        scratch_storage.as_mut_ptr().cast::<Complex<T>>(),
                        scratch_len,
                    )
                };
                run_slice(values, scratch);
            } else {
                run_slice(values, &mut []);
            }
        };
        #[cfg(feature = "fftw")]
        fftw_region(fftw_threads, exec, || run_serial(values));
        #[cfg(not(feature = "fftw"))]
        run_serial(values);
    } else {
        let value_slots = JobSlots(values.as_mut_ptr());
        let scratch_slots = storage
            .as_mut()
            .map(|s| JobSlots(s.as_mut_ptr().cast::<MaybeUninit<Complex<T>>>()));
        exec.fork(jobs, |job, _child| {
            let start = job * per_job;
            let end = start.saturating_add(per_job).min(lanes);
            if start >= end {
                return;
            }
            // SAFETY: distinct jobs own disjoint lane ranges
            // `[start * fft_len .. end * fft_len)` inside `values`, and
            // `Exec::fork` joins before `values` is used again.
            let job_values = unsafe { value_slots.slice(start * fft_len, (end - start) * fft_len) };
            if let Some(scratch_slots) = &scratch_slots {
                // SAFETY: job < jobs, and the checked slab has jobs disjoint scratch_len ranges.
                let scratch_storage =
                    unsafe { scratch_slots.slice(job * scratch_len, scratch_len) };
                scratch_storage.fill(MaybeUninit::new(Complex::zero()));
                // SAFETY: every vendor scratch element was initialized immediately above.
                let scratch = unsafe {
                    std::slice::from_raw_parts_mut(
                        scratch_storage.as_mut_ptr().cast::<Complex<T>>(),
                        scratch_len,
                    )
                };
                run_slice(job_values, scratch);
            } else {
                run_slice(job_values, &mut []);
            }
        });
    }
    if let Some(storage) = storage {
        Complex::<T>::pool_release(buffers, storage);
    }
    Ok(())
}

/// Execute a real-to-complex or complex-to-real transform with a `realfft` plan.
///
/// The input lanes gather the real (R2C) or one-sided spectrum (C2R) values; the
/// plan produces the spectrum (R2C) or the real output (C2R). The normalization
/// is folded into the scatter, like the complex path.
#[allow(clippy::too_many_arguments)]
// INVARIANT: these arguments are validated FFT metadata and the two borrowed
// buffers; no public configurable operation descriptor is duplicated here.
/// # Safety
/// The caller proves the input and output lengths match the validated lane
/// coverage and that real transforms are out of place (`input` is `Some`).
pub(super) unsafe fn execute_real<T, O>(
    input: Option<Input<'_, T>>,
    in_shape: &[usize],
    axis: usize,
    fft_len: usize,
    out_axis_len: usize,
    operation: FftOperation,
    norm: FftNorm,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    output: &mut [MaybeUninit<O>],
    project: impl Fn(Complex<T>) -> O + Sync,
    #[cfg_attr(not(feature = "fftw"), allow(unused_mut))] mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar + PoolScalar,
    O: Send,
    Complex<T>: PoolScalar,
{
    let LaneLayout {
        stride,
        in_block,
        out_block,
        lanes,
        input_len,
        output_len,
    } = LaneLayout::new(in_shape, axis, out_axis_len)?;
    let in_len = in_shape[axis];
    let input_actual = match &input {
        Some(Input::Complex(values)) => values.len(),
        Some(Input::Real(values)) => values.len(),
        None => 0,
    };
    if input_actual != input_len || output.len() != output_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "buffer length",
            "FFT buffers do not match validated lane coverage",
        ));
    }
    if lanes == 0 {
        return Ok(());
    }
    #[cfg_attr(not(feature = "fftw"), allow(unused_variables))]
    let (jobs, fftw_threads) = lane_parallelism(plans, lanes, output_len, &exec);
    #[cfg(feature = "fftw")]
    let fftw = plans
        .fftw()
        .map(|(provider, cache)| {
            fftw_region(fftw_threads, exec.reborrow(), || {
                provider.plan::<T>(cache, fft_len, operation, fftw_threads)
            })
        })
        .transpose()?;
    #[cfg(feature = "fftw")]
    let plan = fftw
        .is_none()
        .then(|| cached_real_plan::<T, _>(plans, fft_len, operation.is_forward()));
    #[cfg(not(feature = "fftw"))]
    let plan = Some(cached_real_plan::<T, _>(
        plans,
        fft_len,
        operation.is_forward(),
    ));
    let scale = scale_for::<T>(norm, operation.is_forward(), fft_len)?;
    let per_job = lanes.div_ceil(jobs);
    let out = Output {
        pointer: output.as_mut_ptr(),
        _borrow: PhantomData,
    };
    let real_len = fft_len;
    let spectrum_len = fft_len / 2 + 1;
    let even_length = fft_len.is_multiple_of(2);
    let mirror_end = if even_length {
        spectrum_len - 1
    } else {
        spectrum_len
    };
    // `R2cFull` asks for the full spectrum, so the lane holds room for the
    // conjugate mirror as well as the plan's non-negative half.
    let lane_len = out_axis_len.max(spectrum_len);
    let complex_len = if operation == FftOperation::C2r {
        spectrum_len
    } else {
        lane_len
    };
    let scratch_len = match &plan {
        Some(RealPlan::Forward(plan)) => plan.get_scratch_len(),
        Some(RealPlan::Inverse(plan)) => plan.get_scratch_len(),
        None => 0,
    };
    let complex_job_len = complex_len.checked_add(scratch_len).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument("fft", "scratch length", "overflows usize")
    })?;
    let real_total = super::checked_mul("fft", "parallel real lanes", jobs, real_len)?;
    let complex_total = super::checked_mul("fft", "parallel complex lanes", jobs, complex_job_len)?;
    // INVARIANT: realfft's safe API requires initialized mutable output and
    // scratch slices. Initialize each pooled slab once; per-lane gathering
    // below only zeroes semantic padding, never the overwritten output.
    let mut real_lanes = zeroed_lane_scratch::<T>(buffers, real_total);
    let mut complex_lanes = zeroed_lane_scratch::<Complex<T>>(buffers, complex_total);
    let run = |job: usize,
               real_lane: &mut [T],
               complex_storage: &mut [Complex<T>]|
     -> tenferro_tensor::Result<()> {
        let (complex_lane, scratch) = complex_storage.split_at_mut(complex_len);
        let start = job * per_job;
        let end = start.saturating_add(per_job).min(lanes);
        if start >= end {
            return Ok(());
        }
        let mut outer_index = start / stride;
        let mut inner = start % stride;
        let mut input_base = outer_index * in_block + inner;
        let mut output_base = outer_index * out_block + inner;
        let copy_len = in_len.min(real_len);
        for _ in start..end {
            match (&input, operation) {
                (Some(Input::Real(values)), FftOperation::R2cFull | FftOperation::R2cOnesided) => {
                    // Only missing input samples are semantic padding. Every
                    // spectrum value is overwritten by realfft or mirroring.
                    real_lane[copy_len..].fill(T::zero());
                    for (slot, offset) in real_lane
                        .iter_mut()
                        .zip((input_base..).step_by(stride))
                        .take(copy_len)
                    {
                        *slot = values[offset];
                    }
                    if let Some(RealPlan::Forward(plan)) = &plan {
                        plan.process_with_scratch(
                            real_lane,
                            complex_lane[..spectrum_len].as_mut(),
                            scratch,
                        )
                        .map_err(|error| {
                            tenferro_tensor::Error::runtime_state(
                                "fft",
                                format!("real-to-complex plan rejected the lane buffers: {error}"),
                            )
                        })?;
                    }
                    #[cfg(feature = "fftw")]
                    if let Some(plan) = &fftw {
                        plan.real(real_lane, &mut complex_lane[..spectrum_len]);
                    }
                    // Fill the negative-frequency half only when the caller
                    // asked for the full spectrum; the one-sided output already
                    // holds every requested bin.
                    if out_axis_len > spectrum_len {
                        for k in 1..mirror_end {
                            let mirrored = complex_lane[k].conj();
                            complex_lane[out_axis_len - k] = mirrored;
                        }
                    }
                    for (value, offset) in complex_lane
                        .iter()
                        .take(out_axis_len)
                        .zip((output_base..).step_by(stride))
                    {
                        let value = if scale == T::one() {
                            *value
                        } else {
                            *value * scale
                        };
                        // SAFETY: each lane owns indices base + k*stride,
                        // k<out_axis_len; the jobs tile the checked output.
                        unsafe {
                            out.write(offset, project(value));
                        }
                    }
                }
                (Some(Input::Complex(values)), FftOperation::C2r) => {
                    complex_lane[copy_len.min(spectrum_len)..].fill(Complex::zero());
                    for (slot, offset) in complex_lane
                        .iter_mut()
                        .zip((input_base..).step_by(stride))
                        .take(copy_len.min(spectrum_len))
                    {
                        *slot = values[offset];
                    }
                    // A real inverse transform treats the one-sided spectrum as
                    // Hermitian: DC is real for every length. A Nyquist bin
                    // exists only for even lengths; the final odd-length bin
                    // keeps its imaginary component.
                    if spectrum_len > 0 {
                        complex_lane[0] = Complex::new(complex_lane[0].re, T::zero());
                        if even_length {
                            let last = spectrum_len - 1;
                            complex_lane[last] = Complex::new(complex_lane[last].re, T::zero());
                        }
                    }
                    if let Some(RealPlan::Inverse(plan)) = &plan {
                        plan.process_with_scratch(complex_lane, real_lane, scratch)
                            .map_err(|error| {
                                tenferro_tensor::Error::runtime_state(
                                    "fft",
                                    format!(
                                        "complex-to-real plan rejected the lane buffers: {error}"
                                    ),
                                )
                            })?;
                    }
                    #[cfg(feature = "fftw")]
                    if let Some(plan) = &fftw {
                        plan.real(real_lane, complex_lane);
                    }
                    for (value, offset) in real_lane
                        .iter()
                        .take(out_axis_len)
                        .zip((output_base..).step_by(stride))
                    {
                        let value = if scale == T::one() {
                            *value
                        } else {
                            *value * scale
                        };
                        // SAFETY: each lane owns indices base + k*stride,
                        // k<out_axis_len; the jobs tile the checked output.
                        unsafe {
                            out.write(offset, project(Complex::new(value, T::zero())));
                        }
                    }
                }
                _ => {
                    return Ok(());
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
        #[cfg(feature = "fftw")]
        let result = fftw_region(fftw_threads, exec, || {
            run(0, &mut real_lanes, &mut complex_lanes)
        });
        #[cfg(not(feature = "fftw"))]
        let result = run(0, &mut real_lanes, &mut complex_lanes);
        result
    } else {
        let real_slots = JobSlots(real_lanes.as_mut_ptr());
        let complex_slots = JobSlots(complex_lanes.as_mut_ptr());
        let first_error = std::sync::Mutex::new(None);
        exec.fork(jobs, |job, _child| {
            // SAFETY: each job owns one checked, disjoint range of each slab.
            let outcome = run(
                job,
                unsafe { real_slots.slice(job * real_len, real_len) },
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
