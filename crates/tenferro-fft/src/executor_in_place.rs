//! In-place FFTs, real-to-real transforms (DCT/DST I–IV), and discrete
//! Hartley transforms (DHT) on a caller's borrowed CPU buffer (#2985, #3100).
//!
//! [`FftExecutor::fftn_in_place`] and its siblings transform a compact
//! column-major `C32`/`C64` CPU buffer one axis at a time, in place, through
//! the single-axis lane machinery (executing directly on the caller's lines
//! when the axis has unit stride, and gathering/scattering through per-job pool
//! scratch when strided).
//! [`FftExecutor::r2r_in_place`] and [`FftExecutor::dht_in_place`] transform a
//! compact column-major `F32`/`F64`/`C32`/`C64` CPU buffer in place along one
//! selected axis without caller-side staging buffers.
//! Unlike `_into`, no full-size intermediate tensor or whole-grid copy is
//! staged. The C2C entries also transform a CUDA buffer on its own engine
//! through `crate::cuda::in_place` (#3025); the R2R and DHT ones do not.

use tenferro_tensor::{AxisVec, DType, Engine, MemoryKind, ShapeVec, TensorWrite};

use crate::{
    DhtOptions, FftExecutor, FftNorm, FftOperation, FftOptions, FftnOptions, R2rNorm, R2rOptions,
};

type Result<T> = tenferro_tensor::Result<T>;

/// [`FftnOptions`]' axis defaulting (`FftnOptions::resolved_axes`) into inline
/// storage, so a warmed call up to rank 8 allocates nothing for its axes.
fn resolved_axes(options: &FftnOptions, rank: usize) -> AxisVec {
    if !options.axes.is_empty() {
        return options.axes.iter().copied().collect();
    }
    let count = options.shape.as_ref().map_or(rank, |s| s.len().min(rank));
    (rank - count..rank)
        .map(|axis| isize::try_from(axis).unwrap_or(isize::MAX))
        .collect()
}

fn validate_host_compact(name: &'static str, data: &TensorWrite<'_>) -> Result<()> {
    if !is_plain_host(data) {
        return Err(tenferro_tensor::Error::unsupported(
            name,
            "in-place FFT requires plain host storage; device, managed and backend \
             buffers are not transformed in place and nothing is transferred",
        ));
    }
    // INVARIANT: an owned Tensor is compact column-major by construction; only a
    // borrowed view is inspected, through the allocation-free compactness query
    // (never `strides()`, which builds a Vec).
    if matches!(data, TensorWrite::View(_)) && !data.is_col_major_contiguous()? {
        return Err(tenferro_tensor::Error::unsupported(
            name,
            "in-place FFT requires a compact column-major buffer",
        ));
    }
    Ok(())
}

/// Whether `data` is plain host storage: not device or managed memory, not a
/// backend buffer, and not tied to an allocation domain. Metadata only.
fn is_plain_host(data: &TensorWrite<'_>) -> bool {
    let read = data.as_read();
    !matches!(
        read.placement().memory_kind,
        MemoryKind::Device | MemoryKind::Managed
    ) && data.is_host_memory()
        && read.allocation_domain().is_none()
}

/// Validate the metadata of an in-place C2C request before any byte is
/// written, returning the normalized axes. Placement and compactness are
/// checked by the engine's own path.
///
/// `axes` are the requested (signed) axes after the `FftnOptions` defaulting
/// rule; `lengths` are the requested transform lengths, which may only repeat
/// the existing extents because an in-place transform cannot change a shape.
fn validate(
    name: &'static str,
    data: &TensorWrite<'_>,
    axes: &[isize],
    lengths: Option<&[usize]>,
) -> Result<ShapeVec> {
    let dtype = data.dtype();
    if !matches!(dtype, DType::C32 | DType::C64) {
        return Err(crate::tensor_unsupported_dtype(name, dtype, "C32 or C64"));
    }
    let shape = data.shape();
    let rank = shape.len();
    if rank == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            name,
            "rank",
            "FFT requires rank >= 1",
        ));
    }
    if axes.is_empty() {
        return Err(tenferro_tensor::Error::invalid_argument(
            name,
            "axes",
            "FFT requires at least one axis",
        ));
    }
    let mut normalized = ShapeVec::new();
    for &axis in axes {
        let axis = crate::normalize_axis(name, axis, rank)?;
        if normalized.contains(&axis) {
            return Err(tenferro_tensor::Error::invalid_argument(
                name,
                "axes",
                format!("axis {axis} is repeated"),
            ));
        }
        normalized.push(axis);
    }
    if let Some(lengths) = lengths {
        if lengths.len() != normalized.len() {
            return Err(tenferro_tensor::Error::invalid_argument(
                name,
                "shape",
                format!(
                    "expected {} requested lengths for {} axes, got {}",
                    normalized.len(),
                    normalized.len(),
                    lengths.len()
                ),
            ));
        }
        if let Some((&axis, &len)) = normalized
            .iter()
            .zip(lengths)
            .find(|(&axis, &len)| len != shape[axis])
        {
            return Err(tenferro_tensor::Error::invalid_argument(
                name,
                "shape",
                format!(
                    "an in-place FFT cannot change a length: requested {len} on axis {axis} of extent {}",
                    shape[axis]
                ),
            ));
        }
    }
    if let Some(&axis) = normalized.iter().find(|&&axis| shape[axis] == 0) {
        return Err(tenferro_tensor::Error::invalid_argument(
            name,
            "shape",
            format!("transform length must be positive (axis {axis} has extent 0)"),
        ));
    }
    Ok(normalized)
}

/// Validate every argument of a single-axis in-place R2R or DHT request before
/// any byte is written, returning the normalized axis.
fn validate_r2r(
    name: &'static str,
    data: &TensorWrite<'_>,
    axis: isize,
    requested_len: Option<usize>,
    operation: FftOperation,
) -> Result<usize> {
    let dtype = data.dtype();
    if !matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
        return Err(crate::tensor_unsupported_dtype(
            name,
            dtype,
            crate::expected_dtype_description(operation),
        ));
    }
    let shape = data.shape();
    let rank = shape.len();
    if rank == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            name,
            "rank",
            "FFT requires rank >= 1",
        ));
    }
    let axis = crate::normalize_axis(name, axis, rank)?;
    let axis_len = shape[axis];
    if let Some(len) = requested_len {
        if len != axis_len {
            return Err(tenferro_tensor::Error::invalid_argument(
                name,
                "n",
                format!(
                    "an in-place FFT cannot change a length: requested {len} on axis {axis} of extent {axis_len}"
                ),
            ));
        }
    }
    crate::validate_r2r_or_dht_len(name, "shape", operation, axis_len)?;
    validate_host_compact(name, data)?;
    Ok(axis)
}

/// Validate, then run a single-axis in-place R2R or DHT transform on a CPU engine.
#[allow(clippy::too_many_arguments)]
// INVARIANT: the arguments are one borrowed buffer, its validated request and
// the caller-held resources; no public descriptor is duplicated.
fn execute_r2r(
    name: &'static str,
    data: TensorWrite<'_>,
    axis: isize,
    requested_len: Option<usize>,
    operation: FftOperation,
    norm: R2rNorm,
    executor: &mut FftExecutor,
    engine: &mut dyn Engine,
) -> Result<()> {
    let normalized = validate_r2r(name, &data, axis, requested_len, operation)?;
    let shape: ShapeVec = data.shape().iter().copied().collect();
    let empty = shape.contains(&0);
    crate::with_cpu_engine(engine, |cpu| {
        if empty {
            // An unselected zero extent leaves nothing to transform; the
            // engine and provider were still checked.
            return crate::cache::ExtensionFftPlanCache::for_engine(
                executor.plans.store_mut(),
                cpu,
            )
            .map(drop);
        }
        crate::cpu::execute_in_place_r2r(
            cpu,
            data,
            &shape,
            normalized,
            operation,
            norm,
            executor.plans.store_mut(),
        )
    })
    .unwrap_or_else(|| {
        Err(tenferro_tensor::Error::unsupported(
            name,
            "in-place FFT runs on a CpuEngine only; other engines (including CUDA) are \
             not supported and no host transfer or `_into` fallback is made",
        ))
    })
}

/// Validate, then run the per-axis in-place transforms on a CPU or CUDA engine.
#[allow(clippy::too_many_arguments)]
// INVARIANT: the arguments are one borrowed buffer, its validated request and
// the caller-held resources; no public descriptor is duplicated.
fn execute(
    name: &'static str,
    data: TensorWrite<'_>,
    axes: &[isize],
    lengths: Option<&[usize]>,
    operation: FftOperation,
    norm: FftNorm,
    executor: &mut FftExecutor,
    engine: &mut dyn Engine,
) -> Result<()> {
    let normalized = validate(name, &data, axes, lengths)?;
    // An engine need not expose the same capability twice (`native_engine` may
    // answer only once), so a valid call is decided and run within one visit.
    // The buffer's placement picks the engine to ask: a host buffer asks the
    // CPU, any other buffer asks CUDA. The other backend is visited only to
    // report why the call is rejected, with that backend's own error.
    let host = is_plain_host(&data);
    let mut slot = Some(data);
    #[cfg(feature = "cuda")]
    if !host {
        if let Some(result) = execute_on_cuda(name, &mut slot, &normalized, operation, norm, engine)
        {
            return result;
        }
    }
    if host {
        if let Some(result) = execute_on_cpu(
            name,
            &mut slot,
            &normalized,
            operation,
            norm,
            executor,
            engine,
        ) {
            return result;
        }
        // A host buffer on a CUDA engine: its placement check rejects it.
        #[cfg(feature = "cuda")]
        if let Some(result) = execute_on_cuda(name, &mut slot, &normalized, operation, norm, engine)
        {
            return result;
        }
    }
    if let Some(data) = &slot {
        validate_host_compact(name, data)?;
    }
    Err(tenferro_tensor::Error::unsupported(
        name,
        "in-place C2C FFT runs on a CpuEngine, or on a CudaEngine with the `cuda` \
         feature; no host transfer or `_into` fallback is made",
    ))
}

/// The buffer an engine visit takes was already consumed by an earlier visit.
fn consumed_buffer() -> tenferro_tensor::Error {
    tenferro_tensor::Error::Internal("in-place FFT buffer was consumed by an earlier visit".into())
}

/// Run the per-axis transforms if `engine` is a CPU engine (one visit); `None`
/// leaves `slot` untouched.
fn execute_on_cpu(
    name: &'static str,
    slot: &mut Option<TensorWrite<'_>>,
    normalized: &[usize],
    operation: FftOperation,
    norm: FftNorm,
    executor: &mut FftExecutor,
    engine: &mut dyn Engine,
) -> Option<Result<()>> {
    crate::with_cpu_engine(engine, |cpu| {
        let data = slot.take().ok_or_else(consumed_buffer)?;
        validate_host_compact(name, &data)?;
        let shape: ShapeVec = data.shape().iter().copied().collect();
        if shape.contains(&0) {
            // An unselected zero extent leaves nothing to transform; the
            // engine and provider were still checked.
            return crate::cache::ExtensionFftPlanCache::for_engine(
                executor.plans.store_mut(),
                cpu,
            )
            .map(drop);
        }
        crate::cpu::execute_in_place_axes(
            cpu,
            data,
            &shape,
            normalized,
            operation,
            norm,
            executor.plans.store_mut(),
        )
    })
}

/// Run the transforms if `engine` is a CUDA engine (one visit). cuFFT plans are
/// device-bound, so they go into the engine's own store and never into the
/// executor's cache (#2206).
#[cfg(feature = "cuda")]
fn execute_on_cuda(
    name: &'static str,
    slot: &mut Option<TensorWrite<'_>>,
    normalized: &[usize],
    operation: FftOperation,
    norm: FftNorm,
    engine: &mut dyn Engine,
) -> Option<Result<()>> {
    crate::with_cuda_engine(engine, |cuda| {
        let data = slot.as_mut().ok_or_else(consumed_buffer)?;
        crate::cuda::in_place::execute_c2c(cuda, data, normalized, operation, norm, name)
    })
}

impl FftExecutor {
    /// Forward n-dimensional FFT of `data`, in place.
    ///
    /// `data` is a compact column-major `C32`/`C64` buffer (an owned
    /// [`Tensor`](tenferro_tensor::Tensor) or a borrowed view, e.g.
    /// `TypedTensorWrite::from_view(view).into_tensor_write()`) where `engine`
    /// computes: plain host storage for a [`CpuEngine`](tenferro_cpu::CpuEngine),
    /// or, with the `cuda` feature, an allocation of the `CudaEngine`'s own
    /// runtime. Nothing is transferred.
    /// The axes follow [`FftnOptions`]: empty `axes` with `shape: None` means
    /// every axis. Each selected axis is transformed in turn, in place (on a
    /// CPU directly on the caller's lines when unit-stride, and through per-lane
    /// pool scratch when strided); no full-size intermediate tensor or whole-grid
    /// copy is made, and only the view's logical span
    /// (`offset..offset + n_elements`) is read or written.
    ///
    /// On CUDA the scratch is cuFFT's work area. Batched transforms are split so
    /// that it stays within 256 MiB. A single transform that covers the whole
    /// buffer cannot be split: its work area can be as large as the buffer, or
    /// several times larger when the length has a large prime factor. cuFFT also
    /// keeps tables inside each plan. The engine's plan cache counts an estimate
    /// of them, and a plan that alone exceeds the cache's byte limit is made
    /// again on every call.
    ///
    /// Definition (FFTW `FFTW_FORWARD`): `y[k] = s * sum_n x[n] exp(-2 pi i n k / N)`
    /// per axis, with `s = 1` for [`FftNorm::Backward`] (the default),
    /// `1 / N` for `Forward` and `1 / sqrt(N)` for `Ortho`.
    ///
    /// Every argument is validated, on every selected axis, before the first
    /// write; a rejected call leaves `data` unchanged. CUDA plans and scratch
    /// also exist before the first write. An execution failure after that leaves
    /// the contents unspecified. A zero extent on an unselected axis is a
    /// validated no-op.
    ///
    /// # Errors
    ///
    /// `Unsupported` for a dtype other than `C32`/`C64`, a non-compact view,
    /// device/managed/backend storage on a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine), an engine that is neither a
    /// `CpuEngine` nor a `CudaEngine`, or a batched CUDA transform whose single
    /// line exceeds the work-area limit; `Validation` for
    /// rank 0, out-of-range or repeated axes, a selected zero extent, or
    /// `shape` entries that differ from the existing extents; `RuntimeState`
    /// for an FFT provider this build cannot run, or for host or foreign-runtime
    /// storage on a `CudaEngine`; `Io` and `BackendSource` when cuFFT cannot be
    /// loaded or fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftnOptions};
    /// use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut executor = FftExecutor::default();
    /// // A 2x2 grid stored after one sentinel element.
    /// let mut storage = vec![Complex64::new(1.0, 0.0); 5];
    /// storage[0] = Complex64::new(-7.0, 0.0);
    /// let view = TypedTensorViewMut::from_slice([2, 2], [1, 2], 1, &mut storage)?;
    /// let data = TypedTensorWrite::from_view(view).into_tensor_write();
    /// executor.fftn_in_place(data, &FftnOptions::default(), &mut engine)?;
    /// assert_eq!(storage[0], Complex64::new(-7.0, 0.0));
    /// assert_eq!(storage[1], Complex64::new(4.0, 0.0));
    /// assert!(storage[2..].iter().all(|v| v.norm() == 0.0));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn fftn_in_place(
        &mut self,
        data: TensorWrite<'_>,
        options: &FftnOptions,
        engine: &mut dyn Engine,
    ) -> Result<()> {
        let axes = resolved_axes(options, data.shape().len());
        execute(
            "FftExecutor::fftn_in_place",
            data,
            &axes,
            options.shape.as_deref(),
            FftOperation::C2cForward,
            options.norm,
            self,
            engine,
        )
    }

    /// Inverse n-dimensional FFT of `data`, in place.
    ///
    /// Same contract as [`fftn_in_place`](Self::fftn_in_place).
    ///
    /// Definition (FFTW `FFTW_BACKWARD`): `x[n] = s * sum_k y[k] exp(+2 pi i n k / N)`
    /// per axis, with `s = 1 / N` for [`FftNorm::Backward`] (the default, so
    /// `ifftn_in_place` undoes `fftn_in_place`), `1` for `Forward` and
    /// `1 / sqrt(N)` for `Ortho`.
    ///
    /// # Errors
    ///
    /// The same conditions as [`fftn_in_place`](Self::fftn_in_place):
    /// `Unsupported` for a dtype other than `C32`/`C64`, a non-compact view,
    /// device/managed/backend storage on a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine), an engine that is neither a
    /// `CpuEngine` nor a `CudaEngine`, or a batched CUDA transform whose single
    /// line exceeds the work-area limit; `Validation` for
    /// rank 0, an out-of-range or repeated axis, a selected zero extent, or
    /// a requested length that differs from the existing extent; `RuntimeState`
    /// for an FFT provider this build cannot run, or for host or foreign-runtime
    /// storage on a `CudaEngine`; `Io` and `BackendSource` when cuFFT cannot be
    /// loaded or fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftnOptions};
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut executor = FftExecutor::default();
    /// let mut grid = Tensor::from_vec_col_major(
    ///     [2, 2],
    ///     vec![Complex64::new(4.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
    /// )?;
    /// executor.ifftn_in_place(TensorWrite::from_tensor(&mut grid), &FftnOptions::default(), &mut engine)?;
    /// assert_eq!(grid.as_slice::<Complex64>()?, &[Complex64::new(1.0, 0.0); 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn ifftn_in_place(
        &mut self,
        data: TensorWrite<'_>,
        options: &FftnOptions,
        engine: &mut dyn Engine,
    ) -> Result<()> {
        let axes = resolved_axes(options, data.shape().len());
        execute(
            "FftExecutor::ifftn_in_place",
            data,
            &axes,
            options.shape.as_deref(),
            FftOperation::C2cInverse,
            options.norm,
            self,
            engine,
        )
    }

    /// Forward FFT of `data` along `options.axis` (default the last axis), in place.
    ///
    /// The one-axis form of [`fftn_in_place`](Self::fftn_in_place), sharing
    /// its validation and execution; `options.n` may only be `None` or the
    /// existing extent of the axis.
    ///
    /// # Errors
    ///
    /// The same conditions as [`fftn_in_place`](Self::fftn_in_place):
    /// `Unsupported` for a dtype other than `C32`/`C64`, a non-compact view,
    /// device/managed/backend storage on a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine), an engine that is neither a
    /// `CpuEngine` nor a `CudaEngine`, or a batched CUDA transform whose single
    /// line exceeds the work-area limit; `Validation` for
    /// rank 0, an out-of-range or repeated axis, a selected zero extent, or
    /// a requested length that differs from the existing extent; `RuntimeState`
    /// for an FFT provider this build cannot run, or for host or foreign-runtime
    /// storage on a `CudaEngine`; `Io` and `BackendSource` when cuFFT cannot be
    /// loaded or fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftOptions};
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut executor = FftExecutor::default();
    /// let mut x = Tensor::from_vec_col_major([2], vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)])?;
    /// executor.fft_in_place(TensorWrite::from_tensor(&mut x), &FftOptions::default(), &mut engine)?;
    /// assert_eq!(x.as_slice::<Complex64>()?, &[Complex64::new(3.0, 0.0), Complex64::new(-1.0, 0.0)]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn fft_in_place(
        &mut self,
        data: TensorWrite<'_>,
        options: &FftOptions,
        engine: &mut dyn Engine,
    ) -> Result<()> {
        execute(
            "FftExecutor::fft_in_place",
            data,
            &[options.axis],
            options.n.as_ref().map(std::slice::from_ref),
            FftOperation::C2cForward,
            options.norm,
            self,
            engine,
        )
    }

    /// Inverse FFT of `data` along `options.axis` (default the last axis), in place.
    ///
    /// The one-axis form of [`ifftn_in_place`](Self::ifftn_in_place).
    ///
    /// # Errors
    ///
    /// The same conditions as [`fftn_in_place`](Self::fftn_in_place):
    /// `Unsupported` for a dtype other than `C32`/`C64`, a non-compact view,
    /// device/managed/backend storage on a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine), an engine that is neither a
    /// `CpuEngine` nor a `CudaEngine`, or a batched CUDA transform whose single
    /// line exceeds the work-area limit; `Validation` for
    /// rank 0, an out-of-range or repeated axis, a selected zero extent, or
    /// a requested length that differs from the existing extent; `RuntimeState`
    /// for an FFT provider this build cannot run, or for host or foreign-runtime
    /// storage on a `CudaEngine`; `Io` and `BackendSource` when cuFFT cannot be
    /// loaded or fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftOptions};
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut executor = FftExecutor::default();
    /// let mut x = Tensor::from_vec_col_major([2], vec![Complex64::new(3.0, 0.0), Complex64::new(-1.0, 0.0)])?;
    /// executor.ifft_in_place(TensorWrite::from_tensor(&mut x), &FftOptions::default(), &mut engine)?;
    /// assert_eq!(x.as_slice::<Complex64>()?, &[Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn ifft_in_place(
        &mut self,
        data: TensorWrite<'_>,
        options: &FftOptions,
        engine: &mut dyn Engine,
    ) -> Result<()> {
        execute(
            "FftExecutor::ifft_in_place",
            data,
            &[options.axis],
            options.n.as_ref().map(std::slice::from_ref),
            FftOperation::C2cInverse,
            options.norm,
            self,
            engine,
        )
    }

    /// Real-to-real transform (DCT/DST I–IV) of `data` along `options.axis`
    /// (default the last axis), in place.
    ///
    /// `data` is a compact column-major `F32`, `F64`, `C32`, or `C64` buffer in
    /// plain host storage (an owned [`Tensor`](tenferro_tensor::Tensor) or a
    /// borrowed view, e.g.
    /// `TypedTensorWrite::from_view(view).into_tensor_write()`). Complex inputs
    /// are transformed componentwise (real and imaginary parts separately),
    /// matching [`r2r_into`](Self::r2r_into). Only the view's logical span
    /// (`offset..offset + n_elements`) is read or written; no whole-batch
    /// staging buffer is allocated.
    ///
    /// Normalization follows FFTW's logical DFT length `L`: `2(n - 1)` for
    /// DCT-I, `2(n + 1)` for DST-I, and `2n` for DCT/DST II–IV.
    /// [`R2rNorm::Inverse`] divides by `L` and does not switch kinds; to invert
    /// an unscaled transform, run `options.kind.inverse_kind()` with
    /// [`R2rNorm::Inverse`]. `options.n` may only be `None` or the existing
    /// extent of the axis.
    ///
    /// Validation and FFTW planning complete before any element is written; a
    /// rejected call leaves `data` unchanged. A zero extent on an unselected
    /// axis is a validated no-op after engine and provider checks.
    ///
    /// # Errors
    ///
    /// `Unsupported` for a dtype other than `F32`/`F64`/`C32`/`C64`, a
    /// non-compact view, device/managed/backend storage, or an engine that is
    /// not a [`CpuEngine`](tenferro_cpu::CpuEngine) (CUDA included);
    /// `Validation` for rank 0, an out-of-range axis, a selected zero extent,
    /// length-1 [`R2rKind::DctI`](crate::R2rKind::DctI), or `options.n` that
    /// differs from the existing extent; `RuntimeState` for an FFT provider
    /// this build cannot run or an FFTW planning failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, R2rKind, R2rOptions};
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut executor = FftExecutor::default();
    /// let mut x = Tensor::from_vec_col_major([2], vec![1.0_f64, 3.0])?;
    /// executor.r2r_in_place(
    ///     TensorWrite::from_tensor(&mut x),
    ///     &R2rOptions::default().kind(R2rKind::DctI),
    ///     &mut engine,
    /// )?;
    /// assert_eq!(x.as_slice::<f64>()?, &[4.0, -2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn r2r_in_place(
        &mut self,
        data: TensorWrite<'_>,
        options: &R2rOptions,
        engine: &mut dyn Engine,
    ) -> Result<()> {
        execute_r2r(
            "FftExecutor::r2r_in_place",
            data,
            options.axis,
            options.n,
            FftOperation::R2r(options.kind),
            options.norm,
            self,
            engine,
        )
    }

    /// Discrete Hartley transform (DHT) of `data` along `options.axis`
    /// (default the last axis), in place.
    ///
    /// `data` is a compact column-major `F32`, `F64`, `C32`, or `C64` buffer in
    /// plain host storage (an owned [`Tensor`](tenferro_tensor::Tensor) or a
    /// borrowed view). Complex inputs are transformed componentwise, matching
    /// [`dht_into`](Self::dht_into). Only the view's logical span
    /// (`offset..offset + n_elements`) is read or written; no whole-batch
    /// staging buffer is allocated.
    ///
    /// Definition (FFTW `FFTW_DHT`): `H[k] = s * sum_j x[j] (cos + sin)(2 pi j k / n)`,
    /// with `s = 1` for [`R2rNorm::None`] and `s = 1 / n` for
    /// [`R2rNorm::Inverse`]. Applying `dht_in_place` again with
    /// [`R2rNorm::Inverse`] recovers the original input. Length-1 DHT preserves
    /// input values bit for bit (including `-0.0` and NaN payloads).
    /// `options.n` may only be `None` or the existing extent of the axis.
    ///
    /// Validation and FFTW planning complete before any element is written; a
    /// rejected call leaves `data` unchanged. A zero extent on an unselected
    /// axis is a validated no-op after engine and provider checks.
    ///
    /// # Errors
    ///
    /// `Unsupported` for a dtype other than `F32`/`F64`/`C32`/`C64`, a
    /// non-compact view, device/managed/backend storage, or an engine that is
    /// not a [`CpuEngine`](tenferro_cpu::CpuEngine) (CUDA included);
    /// `Validation` for rank 0, an out-of-range axis, a selected zero extent,
    /// or `options.n` that differs from the existing extent; `RuntimeState`
    /// for an FFT provider this build cannot run or an FFTW planning failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{DhtOptions, FftExecutor};
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut executor = FftExecutor::default();
    /// let mut x = Tensor::from_vec_col_major([2], vec![1.0_f64, 3.0])?;
    /// executor.dht_in_place(TensorWrite::from_tensor(&mut x), &DhtOptions::default(), &mut engine)?;
    /// assert_eq!(x.as_slice::<f64>()?, &[4.0, -2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dht_in_place(
        &mut self,
        data: TensorWrite<'_>,
        options: &DhtOptions,
        engine: &mut dyn Engine,
    ) -> Result<()> {
        execute_r2r(
            "FftExecutor::dht_in_place",
            data,
            options.axis,
            options.n,
            FftOperation::Dht,
            options.norm,
            self,
            engine,
        )
    }
}
