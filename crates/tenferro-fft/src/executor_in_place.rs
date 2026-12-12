//! In-place complex-to-complex FFTs on a caller's borrowed buffer (#2985).
//!
//! [`FftExecutor::fftn_in_place`] and its siblings transform a compact
//! column-major `C32`/`C64` CPU buffer one axis at a time, in place, through
//! the single-axis lane machinery (executing directly on the caller's lines
//! when the axis has unit stride, and gathering/scattering through per-job pool
//! scratch when strided).
//! Unlike `fftn_into`, a `k`-axis request keeps no `k - 1` full-size
//! intermediate tensors and stages no whole-grid copy.

use tenferro_tensor::{AxisVec, DType, Engine, MemoryKind, ShapeVec, TensorWrite};

use crate::{FftExecutor, FftNorm, FftOperation, FftOptions, FftnOptions};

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

/// Validate every argument of an in-place request before any byte is written,
/// returning the normalized axes.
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
    let read = data.as_read();
    let placement = read.placement();
    let backend_buffer = !data.is_host_memory();
    if matches!(
        placement.memory_kind,
        MemoryKind::Device | MemoryKind::Managed
    ) || backend_buffer
        || read.allocation_domain().is_some()
    {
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
    Ok(normalized)
}

/// Validate, then run the per-axis in-place transforms on a CPU engine.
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
        crate::cpu::execute_in_place_axes(
            cpu,
            data,
            &shape,
            &normalized,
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

impl FftExecutor {
    /// Forward n-dimensional FFT of `data`, in place.
    ///
    /// `data` is a compact column-major `C32`/`C64` buffer in plain host
    /// storage (an owned [`Tensor`](tenferro_tensor::Tensor) or a borrowed
    /// view, e.g. `TypedTensorWrite::from_view(view).into_tensor_write()`).
    /// The axes follow [`FftnOptions`]: empty `axes` with `shape: None` means
    /// every axis. Each selected axis is transformed in turn, in place (directly
    /// on the caller's lines when unit-stride, and through per-lane pool scratch
    /// when strided); no full-size intermediate tensor or whole-grid
    /// copy is made, and only the view's logical span
    /// (`offset..offset + n_elements`) is read or written.
    ///
    /// Definition (FFTW `FFTW_FORWARD`): `y[k] = s * sum_n x[n] exp(-2 pi i n k / N)`
    /// per axis, with `s = 1` for [`FftNorm::Backward`] (the default),
    /// `1 / N` for `Forward` and `1 / sqrt(N)` for `Ortho`.
    ///
    /// Every argument is validated, on every selected axis, before the first
    /// write; a rejected call leaves `data` unchanged. A zero extent on an
    /// unselected axis is a validated no-op.
    ///
    /// # Errors
    ///
    /// `Unsupported` for a dtype other than `C32`/`C64`, a non-compact view,
    /// device/managed/backend storage, or an engine that is not a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine) (CUDA included); `Validation`
    /// for rank 0, out-of-range or repeated axes, a selected zero extent, or
    /// `shape` entries that differ from the existing extents; `RuntimeState`
    /// for an FFT provider this build cannot run.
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
    /// device/managed/backend storage, or an engine that is not a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine) (CUDA included); `Validation`
    /// for rank 0, an out-of-range or repeated axis, a selected zero extent, or
    /// a requested length that differs from the existing extent; `RuntimeState`
    /// for an FFT provider this build cannot run.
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
    /// device/managed/backend storage, or an engine that is not a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine) (CUDA included); `Validation`
    /// for rank 0, an out-of-range or repeated axis, a selected zero extent, or
    /// a requested length that differs from the existing extent; `RuntimeState`
    /// for an FFT provider this build cannot run.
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
    /// device/managed/backend storage, or an engine that is not a
    /// [`CpuEngine`](tenferro_cpu::CpuEngine) (CUDA included); `Validation`
    /// for rank 0, an out-of-range or repeated axis, a selected zero extent, or
    /// a requested length that differs from the existing extent; `RuntimeState`
    /// for an FFT provider this build cannot run.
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
}
