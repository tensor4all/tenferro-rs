//! Validated targets, write guards and submission tokens (K1–K5, O3).

use std::{fmt, mem::MaybeUninit, num::NonZeroU64, ptr};

use strided_basic::{replay_map_raw, replay_map_raw_fused, Exec};

use crate::{
    engine::Placement,
    error::Error,
    layout::Layout,
    op::{Extent, Meta, Operand},
    storage::{next_id, DeviceMemory, Domain, ExternalPayload, Storage},
    tensor::{DType, Element, Tensor, TensorError, View},
};

/// A scalar coefficient for a `Combine` target.
///
/// # Examples
///
/// ```
/// use tenferro_core::target::Coeff;
/// let c = Coeff::complex(1.0, -2.0);
/// assert_eq!((c.re, c.im), (1.0, -2.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coeff {
    /// Real part.
    pub re: f64,
    /// Imaginary part; zero for real output dtypes.
    pub im: f64,
}

impl Coeff {
    /// Creates a real coefficient.
    ///
    /// # Examples
    ///
    /// ```
    /// let c = tenferro_core::target::Coeff::real(0.5);
    /// assert_eq!(c.im, 0.0);
    /// ```
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Creates a complex coefficient.
    ///
    /// # Examples
    ///
    /// ```
    /// let c = tenferro_core::target::Coeff::complex(0.5, 0.25);
    /// assert_eq!(c.re, 0.5);
    /// ```
    pub const fn complex(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Returns whether both components are zero.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_core::target::Coeff::real(0.0).is_zero());
    /// ```
    pub fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    /// Whether `dtype` has this arithmetic and represents both parts.
    pub(crate) fn validate(self, dtype: DType) -> Result<(), Error> {
        let single = |part: f64| part.is_nan() || f64::from(part as f32) == part;
        let valid = match dtype {
            DType::F32 => self.im == 0.0 && single(self.re),
            DType::F64 => self.im == 0.0,
            DType::C32 => single(self.re) && single(self.im),
            DType::C64 => true,
            _ => return Err(Error::Unsupported),
        };
        if valid {
            Ok(())
        } else {
            Err(Error::Coefficient)
        }
    }
}

/// How an output updates its destination (K4).
///
/// # Examples
///
/// ```
/// use tenferro_core::target::{Coeff, TargetMode};
/// let mode = TargetMode::Combine {
///     alpha: Coeff::real(1.0),
///     beta: Coeff::real(0.0),
/// };
/// assert!(matches!(mode, TargetMode::Combine { .. }));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TargetMode {
    /// Write the result without reading the old values.
    Overwrite,
    /// Compute `out = alpha * result + beta * out`.
    Combine {
        /// Coefficient of the new result.
        alpha: Coeff,
        /// Coefficient of the existing destination value.
        beta: Coeff,
    },
}

/// Destination metadata passed to [`crate::op::Op::support`] (O1, K4). It has
/// no access to storage.
///
/// # Examples
///
/// ```
/// use tenferro_core::{
///     layout::Layout,
///     op::{Dims, Meta},
///     target::{TargetMeta, TargetMode},
///     tensor::DType,
/// };
/// let layout = Layout::compact(&[2])?;
/// let meta = Meta::new(DType::F64, Dims::new(&[2]));
/// let target = TargetMeta::host(&meta, &layout, TargetMode::Overwrite);
/// assert_eq!(target.layout, Some(&layout));
/// # Ok::<(), tenferro_core::layout::LayoutError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetMeta<'a> {
    /// Dtype, extents and their class as the op inferred them (O3).
    pub meta: &'a Meta,
    /// Requested layout. `None` for a fresh deferred output, whose extents
    /// are not known yet.
    pub layout: Option<&'a Layout>,
    /// Requested update mode.
    pub mode: TargetMode,
    /// Where the destination lives.
    pub placement: Placement,
}

impl<'a> TargetMeta<'a> {
    /// Describes a host destination.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{layout::Layout, op::Meta, target::{TargetMeta, TargetMode}};
    /// fn overwrite<'a>(meta: &'a Meta, layout: &'a Layout) -> TargetMeta<'a> {
    ///     TargetMeta::host(meta, layout, TargetMode::Overwrite)
    /// }
    /// ```
    pub fn host(meta: &'a Meta, layout: &'a Layout, mode: TargetMode) -> Self {
        Self {
            meta,
            layout: Some(layout),
            mode,
            placement: Placement::Host,
        }
    }

    /// Whether a compact result can be written here without further work: the
    /// request is an exact overwrite of a compact or fresh destination.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::target::TargetMeta;
    /// fn direct(y: &[TargetMeta<'_>]) -> bool { y.iter().all(TargetMeta::is_compact_overwrite) }
    /// ```
    #[inline]
    pub fn is_compact_overwrite(&self) -> bool {
        self.mode == TargetMode::Overwrite && self.layout.is_none_or(Layout::is_compact)
    }
}

/// Proof that an engine created one submission for one acquisition of a
/// device target (K2). It is consumed by [`Target::finish_enqueued`].
///
/// # Examples
///
/// ```
/// use tenferro_core::target::SubmissionToken;
/// fn takes_token(_: SubmissionToken) {}
/// ```
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a device target is finished by `finish_enqueued(token)`"]
pub struct SubmissionToken {
    /// Never repeats within the process, not even in another engine of the same
    /// domain. It therefore also names the engine, its domain, the target and
    /// the generation of the target.
    submission: NonZeroU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    /// Allocated by the entry: uninitialised until the kernel writes it.
    Fresh,
    /// The caller's initialised destination.
    Caller,
    /// The storage of the consumed operand that [`Operand::InTarget`] places
    /// in this output.
    Donated { output: usize },
}

/// What the entry tracks for one target while the kernel runs.
#[derive(Debug)]
pub(crate) struct TargetState {
    pub(crate) origin: Origin,
    pub(crate) mode: TargetMode,
    /// The shape is final: always for `Exact`, after `publish` for `Bounded`
    /// and after `allocate` for `Deferred`.
    shaped: bool,
    /// Full coverage was declared for the current acquisition (K2).
    pub(crate) written: bool,
    /// The submission whose token finishes this acquisition.
    pending: Option<NonZeroU64>,
}

impl TargetState {
    #[inline]
    pub(crate) fn new(origin: Origin, mode: TargetMode, extent: Extent) -> Self {
        Self {
            origin,
            mode,
            shaped: extent == Extent::Exact,
            written: false,
            pending: None,
        }
    }

    #[inline]
    fn acquire(&mut self) {
        self.written = false;
        self.pending = None;
    }

    #[inline]
    fn finish(&mut self) {
        self.written = self.shaped;
    }
}

/// An exclusive destination of a validated invocation.
///
/// # Examples
///
/// ```
/// use tenferro_core::target::Target;
/// fn takes_target(_: &mut Target<'_>) {}
/// ```
pub struct Target<'a> {
    tensor: &'a mut Tensor,
    state: &'a mut TargetState,
    meta: &'a Meta,
}

impl<'a> Target<'a> {
    #[inline]
    pub(crate) fn new(tensor: &'a mut Tensor, state: &'a mut TargetState, meta: &'a Meta) -> Self {
        Self {
            tensor,
            state,
            meta,
        }
    }

    /// The validated layout. A deferred output has zero extents until
    /// [`Execution::allocate`](crate::engine::Execution::allocate).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{layout::Layout, target::Target};
    /// fn layout<'a>(t: &'a Target<'_>) -> &'a Layout { t.layout() }
    /// ```
    #[inline]
    pub fn layout(&self) -> &Layout {
        self.tensor.layout()
    }

    /// The validated dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{target::Target, tensor::DType};
    /// fn dtype(t: &Target<'_>) -> DType { t.dtype() }
    /// ```
    #[inline]
    pub fn dtype(&self) -> DType {
        self.tensor.dtype()
    }

    /// Whether the elements are still uninitialised.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fresh(t: &Target<'_>) -> bool { t.is_fresh() }
    /// ```
    #[inline]
    pub fn is_fresh(&self) -> bool {
        self.state.origin == Origin::Fresh
    }

    /// Whether the target holds a consumed operand, the one whose
    /// [`Operand::InTarget`] names this output.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn donated(t: &Target<'_>) -> bool { t.is_donated() }
    /// ```
    #[inline]
    pub fn is_donated(&self) -> bool {
        matches!(self.state.origin, Origin::Donated { .. })
    }

    /// The update that the kernel must perform.
    ///
    /// This is [`TargetMode::Overwrite`] when the entry stages the result;
    /// only a natively supported combine shows its coefficients.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::target::{Target, TargetMode};
    /// fn overwrite(t: &Target<'_>) -> bool { t.mode() == TargetMode::Overwrite }
    /// ```
    #[inline]
    pub fn mode(&self) -> TargetMode {
        self.state.mode
    }

    /// The device memory, if it is a backend's `M`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{storage::DeviceMemory, target::Target};
    /// fn memory<'t, M: DeviceMemory>(t: &'t Target<'_>) -> Option<&'t M> { t.device() }
    /// ```
    #[inline]
    pub fn device<M: DeviceMemory>(&self) -> Option<&M> {
        self.tensor.device()
    }

    #[inline]
    pub(crate) fn domain(&self) -> Option<Domain> {
        match self.tensor.storage() {
            Storage::Device(block) => Some(block.domain()),
            _ => None,
        }
    }

    /// Starts a new acquisition for enqueued work.
    pub(crate) fn submit(&mut self) -> SubmissionToken {
        let submission = next_id();
        self.state.acquire();
        self.state.pending = Some(submission);
        SubmissionToken { submission }
    }

    /// Declares that enqueued work writes this device target.
    ///
    /// # Errors
    /// Returns [`Error::Token`] unless the token was created for this target, by
    /// the engine of this call, and the target was not acquired again since.
    ///
    /// # Safety
    /// The enqueued writes cover every logical element with valid values.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::{SubmissionToken, Target}};
    /// fn finish(t: &mut Target<'_>, token: SubmissionToken) -> Result<(), Error> {
    ///     // SAFETY: in this example the enqueued kernel fills the target.
    ///     unsafe { t.finish_enqueued(token) }
    /// }
    /// ```
    pub unsafe fn finish_enqueued(&mut self, token: SubmissionToken) -> Result<(), Error> {
        if self.state.pending.take() != Some(token.submission) {
            return Err(Error::Token);
        }
        self.state.finish();
        Ok(())
    }

    /// Completes an output whose elements are an external payload (T5).
    ///
    /// # Errors
    /// Returns [`TensorError::DType`] unless the payload has the type that
    /// the op inferred, and [`Error::NotFresh`] for a caller destination.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, storage::ExternalPayload, target::Target};
    /// fn write(t: &mut Target<'_>) -> Result<(), Error> {
    ///     t.finish_external(ExternalPayload::new(vec![1_u8]))
    /// }
    /// ```
    pub fn finish_external(&mut self, payload: ExternalPayload) -> Result<(), Error> {
        if !self.is_fresh() {
            return Err(Error::NotFresh);
        }
        if self.dtype() != DType::External(payload.ty()) {
            return Err(TensorError::DType.into());
        }
        self.state.acquire();
        *self.tensor.storage_mut() = Storage::External(payload);
        self.state.finish();
        Ok(())
    }

    /// Checks the extents of a deferred output and gives it storage (O3).
    pub(crate) fn allocate(
        &mut self,
        dims: &[usize],
        storage: impl FnOnce(DType, usize) -> Result<Storage, Error>,
    ) -> Result<(), Error> {
        if self.meta.extent != Extent::Deferred || self.state.shaped {
            return Err(Error::Extent);
        }
        let known = &self.meta.dims;
        let agrees = known.len() == dims.len()
            && known
                .iter()
                .zip(dims)
                .all(|(dim, &extent)| dim.concrete().is_none_or(|known| known == extent));
        if !agrees {
            return Err(Error::Shape);
        }
        let layout = Layout::compact(dims).map_err(TensorError::from)?;
        *self.tensor.storage_mut() = storage(self.dtype(), layout.element_count())?;
        *self.tensor.layout_mut() = layout;
        self.state.shaped = true;
        Ok(())
    }

    /// Borrows a fresh host target for writing.
    ///
    /// # Errors
    /// Returns [`Error::NotFresh`] for an initialised target,
    /// [`Error::Extent`] for a deferred output without storage, and a
    /// [`TensorError`] for another dtype or device memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn ones(t: &mut Target<'_>) -> Result<(), Error> {
    ///     let mut guard = t.acquire_fresh::<f64>()?;
    ///     for slot in guard.as_mut_slice() {
    ///         slot.write(1.0);
    ///     }
    ///     // SAFETY: the loop wrote every element.
    ///     unsafe { guard.finish() };
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn acquire_fresh<T: Element>(&mut self) -> Result<FreshGuard<'_, T>, Error> {
        if !self.is_fresh() {
            return Err(Error::NotFresh);
        }
        if self.tensor.storage().is_vacant() {
            return Err(Error::Extent);
        }
        self.state.acquire();
        // SAFETY (K2): the elements are exposed as uninitialised, and the
        // entry publishes the tensor only after `finish`.
        let (values, layout) = unsafe { self.tensor.span_mut::<T>()? };
        Ok(FreshGuard {
            values,
            layout,
            state: self.state,
            bounded: self.meta.extent == Extent::Bounded,
        })
    }

    /// Borrows an initialised host target for writing: a caller destination
    /// or a donated operand.
    ///
    /// # Errors
    /// Returns [`Error::NotInitialised`] for a fresh target, and a
    /// [`TensorError`] for another dtype or device memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn ones(t: &mut Target<'_>) -> Result<(), Error> {
    ///     t.acquire_mut::<f64>()?.fill(1.0);
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn acquire_mut<T: Element>(&mut self) -> Result<WriteGuard<'_, T>, Error> {
        if self.is_fresh() {
            return Err(Error::NotInitialised);
        }
        self.state.acquire();
        let (values, layout) = self.tensor.initialised_span_mut::<T>()?;
        Ok(WriteGuard {
            values,
            layout,
            state: self.state,
        })
    }

    /// Writes `x[i]` to each element `i` and finishes the target.
    #[inline]
    pub(crate) fn copy_source<T: Element>(
        &mut self,
        x: Source<'_, T>,
        exec: Exec<'_>,
    ) -> Result<(), Error> {
        if self.is_fresh() {
            let guard = self.acquire_fresh::<T>()?;
            copy(x, guard.values, guard.layout, exec)?;
            guard.state.finish();
        } else {
            let guard = self.acquire_mut::<T>()?;
            copy(x, guard.values, guard.layout, exec)?;
            guard.state.finish();
        }
        Ok(())
    }

    /// Puts the elements of `x` into this compact target, in column-major
    /// order and conjugated if the operand says so, lets `update` transform
    /// them in place, and finishes the target.
    ///
    /// Each element is copied once, directly into the target; a donated
    /// operand is already there. This is the safe route for kernels that need
    /// initialised elements.
    ///
    /// # Errors
    /// Returns [`Error::Layout`] for a non-compact target, [`Error::Shape`]
    /// when the element counts differ, [`Error::NotInitialised`] for a donated
    /// operand that another target holds, a [`TensorError`] for another dtype
    /// or device memory, and any error of `update`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::{Error, Operand}, target::Target};
    /// fn double(x: Operand<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    ///     y.load(x, |values: &mut [f64]| {
    ///         values.iter_mut().for_each(|v| *v *= 2.0);
    ///         Ok(())
    ///     })
    /// }
    /// ```
    #[inline]
    pub fn load<T: Element>(
        &mut self,
        x: Operand<'_>,
        update: impl FnOnce(&mut [T]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if !self.layout().is_compact() {
            return Err(Error::Layout);
        }
        match x {
            Operand::InTarget { output, conj } => {
                // Another target cannot reach the operand, and its own
                // elements may be those of a different one.
                if self.state.origin != (Origin::Donated { output }) {
                    return Err(Error::NotInitialised);
                }
                let guard = self.acquire_mut::<T>()?;
                if conj {
                    guard.values.iter_mut().for_each(|v| *v = v.conjugate());
                }
                update(guard.values)?;
                guard.state.finish();
            }
            Operand::Read { view, conj } if self.is_fresh() => {
                let guard = self.acquire_fresh::<T>()?;
                gather(view, conj, guard.values)?;
                // SAFETY (K2, S6): `gather` wrote every element.
                update(unsafe { assume_init_mut(guard.values) })?;
                guard.state.finish();
            }
            Operand::Read { view, conj } => {
                let guard = self.acquire_mut::<T>()?;
                gather(view, conj, guard.values)?;
                update(guard.values)?;
                guard.state.finish();
            }
        }
        Ok(())
    }
}

impl fmt::Debug for Target<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Target")
            .field("tensor", &self.tensor)
            .field("state", &self.state)
            .finish()
    }
}

/// # Safety
/// Every element is initialised.
unsafe fn assume_init_mut<T>(values: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`; the caller vouches for
    // the values.
    unsafe { &mut *(ptr::from_mut(values) as *mut [T]) }
}

/// A place for one element: initialised, or not yet.
pub(crate) trait Slot<T>: Copy + Send + Sync {
    fn put(&mut self, value: T);
    /// Puts a slice of equal length.
    fn copy(slots: &mut [Self], values: &[T]);
}

impl<T: Element> Slot<T> for T {
    #[inline]
    fn put(&mut self, value: T) {
        *self = value;
    }

    #[inline]
    fn copy(slots: &mut [Self], values: &[T]) {
        slots.copy_from_slice(values);
    }
}

impl<T: Element> Slot<T> for MaybeUninit<T> {
    #[inline]
    fn put(&mut self, value: T) {
        self.write(value);
    }

    #[inline]
    fn copy(slots: &mut [Self], values: &[T]) {
        slots.write_copy_of_slice(values);
    }
}

/// Up to this many elements a loop is faster than handing parts of it to other
/// threads.
const DIRECT: usize = 4096;

/// Up to this many elements a traversal takes the axes as they are.
const FUSE: usize = 64;

/// The elements that [`zip`] reads.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a, T> {
    layout: &'a Layout,
    values: &'a [T],
}

impl<'a, T: Element> Source<'a, T> {
    /// Checks everything about the operand, so that a caller can do so before it
    /// acquires the target.
    #[inline]
    pub(crate) fn new(x: View<'a>, dims: &[usize]) -> Result<Self, Error> {
        let layout = x.layout();
        if layout.dims() != dims {
            return Err(Error::Shape);
        }
        let values = x.tensor().readable_span::<T>()?;
        Ok(Self { layout, values })
    }

    /// Whether one loop over both spans is right and fast enough. The spans then
    /// have equal lengths.
    #[inline]
    fn is_direct(&self, y: &Layout, exec: &Exec<'_>) -> bool {
        (exec.is_serial() || self.values.len() <= DIRECT) && self.layout.is_dense_like(y)
    }
}

/// Calls `update(&mut y[i], x[i])` for each logical index `i`. `out` is the span
/// of the layout `y`, which repeats no element.
///
/// Elements that lie in the same order on both sides need no traversal, and a
/// small block would pay more for one than for its elements. Everything that
/// scales or adds comes here, so an element gets the same arithmetic on every way.
#[inline]
pub(crate) fn zip<T: Element, S: Copy + Send + Sync>(
    x: Source<'_, T>,
    out: &mut [S],
    y: &Layout,
    exec: Exec<'_>,
    update: impl Fn(&mut S, T) + Send + Sync,
) -> Result<(), Error> {
    if x.is_direct(y, &exec) {
        for (slot, &value) in out.iter_mut().zip(x.values) {
            update(slot, value);
        }
        return Ok(());
    }
    replay(x, out, y, exec, update)
}

/// [`zip`] that puts each element as it is.
#[inline]
fn copy<T: Element, S: Slot<T>>(
    x: Source<'_, T>,
    out: &mut [S],
    y: &Layout,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if x.is_direct(y, &exec) {
        S::copy(out, x.values);
        return Ok(());
    }
    replay(x, out, y, exec, |slot: &mut S, value: T| slot.put(value))
}

/// [`zip`] for layouts that differ, or for several threads.
#[inline(never)]
fn replay<T: Element, S: Copy + Send + Sync>(
    x: Source<'_, T>,
    out: &mut [S],
    y: &Layout,
    exec: Exec<'_>,
    update: impl Fn(&mut S, T) + Send + Sync,
) -> Result<(), Error> {
    let src = x
        .layout
        .raw_span_ref(x.values, x.layout.span().start)
        .map_err(TensorError::from)?;
    let mut dst = y
        .raw_span_mut(out, y.span().start)
        .map_err(TensorError::from)?;
    // Neither makes a plan, which would be used once. To fuse the axes costs
    // about as much as to copy a hundred elements.
    let replayed = if y.element_count() <= FUSE {
        replay_map_raw(&mut dst, &src, update, exec)
    } else {
        replay_map_raw_fused(&mut dst, &src, update, exec)
    };
    Ok(replayed.map_err(TensorError::from)?)
}

/// Puts every logical element of `x` into `out`, in column-major order.
/// Either all slots are written or an error is returned before the first.
#[inline]
pub(crate) fn gather<T: Element, S: Slot<T>>(
    x: View<'_>,
    conj: bool,
    out: &mut [S],
) -> Result<(), Error> {
    let layout = x.layout();
    if layout.element_count() != out.len() {
        return Err(Error::Shape);
    }
    let values = x.tensor().readable_span::<T>()?;
    if layout.is_contiguous() {
        // The usual operand, whose span is `out` element by element. It needs no
        // token: that has 200 bytes, and to copy one that was just written
        // takes longer than to load a small operand.
        if conj {
            for (slot, &value) in out.iter_mut().zip(values) {
                slot.put(value.conjugate());
            }
        } else {
            S::copy(out, values);
        }
        return Ok(());
    }
    let x = Source { layout, values };
    let y = Layout::compact(layout.dims()).map_err(TensorError::from)?;
    if conj {
        replay(x, out, &y, Exec::serial(), |slot: &mut S, value: T| {
            slot.put(value.conjugate())
        })
    } else {
        replay(x, out, &y, Exec::serial(), |slot: &mut S, value: T| {
            slot.put(value)
        })
    }
}

/// Write access to the uninitialised elements of a fresh, compact target (K2).
///
/// Dropping or forgetting it without `finish` leaves the output incomplete,
/// which the entry reports.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::Error, target::Target};
/// fn fills(t: &mut Target<'_>) -> Result<(), Error> {
///     t.acquire_fresh::<f32>()?.fill(1.0)
/// }
/// ```
#[must_use = "the target is incomplete until the guard is finished"]
pub struct FreshGuard<'g, T> {
    values: &'g mut [MaybeUninit<T>],
    layout: &'g mut Layout,
    state: &'g mut TargetState,
    bounded: bool,
}

impl<T: Element> FreshGuard<'_, T> {
    /// The elements in column-major order: the capacity of a bounded output,
    /// otherwise exactly the elements of the target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn capacity(t: &mut Target<'_>) -> Result<usize, Error> {
    ///     Ok(t.acquire_fresh::<f32>()?.as_mut_slice().len())
    /// }
    /// ```
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [MaybeUninit<T>] {
        self.values
    }

    /// Writes `value(x[i])` to each element `i` and finishes the target.
    #[inline]
    pub(crate) fn write_from(
        self,
        x: Source<'_, T>,
        exec: Exec<'_>,
        value: impl Fn(T) -> T + Send + Sync,
    ) -> Result<(), Error> {
        zip(x, self.values, self.layout, exec, |slot, x: T| {
            slot.write(value(x));
        })?;
        self.state.finish();
        Ok(())
    }

    /// Sets the actual extents of a bounded output, once (O3). The output
    /// then is the compact tensor of these extents at the start of
    /// [`as_mut_slice`](Self::as_mut_slice).
    ///
    /// # Errors
    /// Returns [`Error::Extent`] if the output is not bounded or already has
    /// its extents, and [`Error::Shape`] if they exceed the capacity.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn first_only(t: &mut Target<'_>) -> Result<(), Error> {
    ///     let mut guard = t.acquire_fresh::<f64>()?;
    ///     guard.as_mut_slice()[0].write(1.0);
    ///     guard.publish(&[1])?;
    ///     // SAFETY: the only element of the published shape is written.
    ///     unsafe { guard.finish() };
    ///     Ok(())
    /// }
    /// ```
    pub fn publish(&mut self, dims: &[usize]) -> Result<(), Error> {
        if !self.bounded || self.state.shaped {
            return Err(Error::Extent);
        }
        let capacity = self.layout.dims();
        if dims.len() != capacity.len() || dims.iter().zip(capacity).any(|(d, c)| d > c) {
            return Err(Error::Shape);
        }
        *self.layout = Layout::compact(dims).map_err(TensorError::from)?;
        self.state.shaped = true;
        Ok(())
    }

    /// Declares that every element of the target is written (K2).
    ///
    /// # Safety
    /// Every logical element of the target holds a valid `T`. For a bounded
    /// output these are the first elements, as many as the published extents
    /// have.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn one(t: &mut Target<'_>) -> Result<(), Error> {
    ///     let mut guard = t.acquire_fresh::<f32>()?;
    ///     guard.as_mut_slice().iter_mut().for_each(|slot| { slot.write(1.0); });
    ///     // SAFETY: every slot was written.
    ///     unsafe { guard.finish() };
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub unsafe fn finish(self) {
        self.state.finish();
    }

    /// Writes `value` everywhere and finishes the target.
    ///
    /// # Errors
    /// Returns [`Error::Extent`] for a bounded output without its extents.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn ones(t: &mut Target<'_>) -> Result<(), Error> {
    ///     t.acquire_fresh::<f64>()?.fill(1.0)
    /// }
    /// ```
    pub fn fill(self, value: T) -> Result<(), Error> {
        self.write_all(|_| value)
    }

    /// Writes column-major values and finishes the target.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] when the number of values differs, and
    /// [`Error::Extent`] for a bounded output without its extents.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn write(t: &mut Target<'_>) -> Result<(), Error> {
    ///     t.acquire_fresh::<f64>()?.copy_from(&[1.0])
    /// }
    /// ```
    pub fn copy_from(self, source: &[T]) -> Result<(), Error> {
        if self.layout.element_count() != source.len() {
            return Err(Error::Shape);
        }
        self.write_all(|index| source[index])
    }

    fn write_all(self, value: impl Fn(usize) -> T) -> Result<(), Error> {
        if !self.state.shaped {
            return Err(Error::Extent);
        }
        let count = self.layout.element_count();
        for (index, slot) in self.values[..count].iter_mut().enumerate() {
            slot.write(value(index));
        }
        self.state.finish();
        Ok(())
    }
}

impl<T> fmt::Debug for FreshGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FreshGuard")
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

/// Write access to an initialised target (K2, K3b).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::Error, target::Target};
/// fn fills(t: &mut Target<'_>) -> Result<(), Error> {
///     t.acquire_mut::<f32>()?.fill(1.0);
///     Ok(())
/// }
/// ```
#[must_use = "the target is incomplete until the guard is finished"]
pub struct WriteGuard<'g, T> {
    values: &'g mut [T],
    layout: &'g Layout,
    state: &'g mut TargetState,
}

impl<T: Element> WriteGuard<'_, T> {
    /// The span that the layout reaches, holes included, and nothing else of
    /// the allocation (K3). Element 0 of the slice is the storage element
    /// `layout().span().start`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn first(t: &mut Target<'_>) -> Result<f32, Error> {
    ///     Ok(t.acquire_mut::<f32>()?.as_mut_slice()[0])
    /// }
    /// ```
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.values
    }

    /// The validated layout.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn rank(t: &mut Target<'_>) -> Result<usize, Error> {
    ///     Ok(t.acquire_mut::<f32>()?.layout().dims().len())
    /// }
    /// ```
    #[inline]
    pub fn layout(&self) -> &Layout {
        self.layout
    }

    /// Calls `update(&mut y[i], x[i])` for each element `i` and finishes the
    /// target.
    #[inline]
    pub(crate) fn update_from(
        self,
        x: Source<'_, T>,
        exec: Exec<'_>,
        update: impl Fn(&mut T, T) + Send + Sync,
    ) -> Result<(), Error> {
        zip(x, self.values, self.layout, exec, update)?;
        self.state.finish();
        Ok(())
    }

    /// Declares that every logical element is updated (K2).
    ///
    /// # Safety
    /// Every logical element holds a valid result.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn negate(t: &mut Target<'_>) -> Result<(), Error> {
    ///     let mut guard = t.acquire_mut::<f32>()?;
    ///     guard.as_mut_slice().iter_mut().for_each(|v| *v = -*v);
    ///     // SAFETY: the loop updated every element.
    ///     unsafe { guard.finish() };
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub unsafe fn finish(self) {
        self.state.finish();
    }

    /// Updates every logical element, in column-major order, and finishes the
    /// target. `value` receives the position and the old element.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn count(t: &mut Target<'_>) -> Result<(), Error> {
    ///     t.acquire_mut::<i64>()?.update(|index, _| index as i64);
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn update(self, mut value: impl FnMut(usize, T) -> T) {
        if self.layout.is_contiguous() {
            for (index, slot) in self.values.iter_mut().enumerate() {
                *slot = value(index, *slot);
            }
        } else {
            // `values` is the span of the layout, so its first element is the
            // smallest offset.
            let start = self.layout.span().start;
            for (index, offset) in self.layout.offsets().enumerate() {
                let slot = &mut self.values[offset - start];
                *slot = value(index, *slot);
            }
        }
        self.state.finish();
    }

    /// Writes `value` to every logical element and finishes the target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn ones(t: &mut Target<'_>) -> Result<(), Error> {
    ///     t.acquire_mut::<f64>()?.fill(1.0);
    ///     Ok(())
    /// }
    /// ```
    pub fn fill(self, value: T) {
        self.update(|_, _| value);
    }

    /// Writes column-major values and finishes the target.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] when the number of values differs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::Error, target::Target};
    /// fn write(t: &mut Target<'_>) -> Result<(), Error> {
    ///     t.acquire_mut::<f64>()?.copy_from(&[1.0])
    /// }
    /// ```
    pub fn copy_from(self, source: &[T]) -> Result<(), Error> {
        if self.layout.element_count() != source.len() {
            return Err(Error::Shape);
        }
        self.update(|index, _| source[index]);
        Ok(())
    }
}

impl<T> fmt::Debug for WriteGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WriteGuard")
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}
