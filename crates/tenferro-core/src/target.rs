//! Validated targets, write guards and submission tokens (K1–K5).

use std::{
    marker::PhantomData,
    mem::MaybeUninit,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    layout::Layout,
    op::Error,
    storage::{HostBlock, HostPool, Native},
    tensor::{DType, Element, Tensor, TensorError},
};

static NEXT_TARGET: AtomicU64 = AtomicU64::new(1);

/// A scalar coefficient for a `Combine` target.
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
    /// ```
    /// let c = tenferro_core::target::Coeff::real(0.5);
    /// assert_eq!(c.im, 0.0);
    /// ```
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Creates a complex coefficient.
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
    /// ```
    /// assert!(tenferro_core::target::Coeff::real(0.0).is_zero());
    /// ```
    pub fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    pub(crate) fn validate(self, dtype: DType) -> Result<(), Error> {
        let real_ok = match dtype {
            DType::F32 | DType::C32 => roundtrip_f32(self.re),
            DType::F64 | DType::C64 => true,
            _ => return Err(Error::Unsupported),
        };
        if !real_ok {
            return Err(Error::Coefficient);
        }
        match dtype {
            DType::F32 | DType::F64 => {
                if self.im != 0.0 {
                    return Err(Error::Coefficient);
                }
            }
            DType::C32 => {
                if !roundtrip_f32(self.im) {
                    return Err(Error::Coefficient);
                }
            }
            DType::C64 => {}
            _ => return Err(Error::Unsupported),
        }
        Ok(())
    }
}

fn roundtrip_f32(value: f64) -> bool {
    let narrowed = value as f32;
    narrowed as f64 == value || (narrowed.is_nan() && value.is_nan())
}

/// Requested mode for a caller destination (K4).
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

pub(crate) enum TargetState {
    Fresh,
    Overwrite,
    NativeCombine { alpha: Coeff, beta: Coeff },
    StagedOverwrite,
    Combine { alpha: Coeff, beta: Coeff },
}

/// Destination metadata passed to [`crate::op::Op::support`] (O1, K4).
///
/// ```
/// use tenferro_core::{
///     layout::Layout,
///     target::{TargetMeta, TargetMode},
///     tensor::DType,
/// };
/// let meta = TargetMeta {
///     dtype: DType::F64,
///     layout: Layout::compact(&[2]).unwrap(),
///     mode: TargetMode::Overwrite,
/// };
/// assert_eq!(meta.dtype, DType::F64);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TargetMeta {
    /// Requested destination dtype.
    pub dtype: DType,
    /// Requested destination layout.
    pub layout: Layout,
    /// Requested update mode.
    pub mode: TargetMode,
}

/// A token binding an enqueued completion to one target generation (K2).
///
/// ```
/// use tenferro_core::target::SubmissionToken;
/// fn takes_token(_: SubmissionToken) {}
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmissionToken {
    target: u64,
    generation: u64,
    domain: u64,
    submission: u64,
}

pub(crate) struct TargetRecord {
    pub(crate) dtype: DType,
    pub(crate) layout: Layout,
    pub(crate) state: TargetState,
    id: u64,
    generation: u64,
    domain: u64,
    donated: bool,
    pub(crate) written: bool,
    pub(crate) block: Option<HostBlock>,
}

impl TargetRecord {
    pub(crate) fn fresh_compact(
        dtype: DType,
        layout: Layout,
        len: usize,
        pool: HostPool,
    ) -> Result<Self, Error> {
        let block = Native::uninit(dtype, len, Some(&pool))?;
        Ok(Self {
            dtype,
            layout,
            state: TargetState::Fresh,
            id: NEXT_TARGET.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            domain: 0,
            donated: false,
            written: false,
            block: Some(block),
        })
    }

    pub(crate) fn fresh_with_state(
        dtype: DType,
        layout: Layout,
        len: usize,
        state: TargetState,
        pool: HostPool,
    ) -> Result<Self, Error> {
        let mut record = Self::fresh_compact(dtype, layout, len, pool)?;
        record.state = state;
        Ok(record)
    }

    pub(crate) fn donated(dtype: DType, layout: Layout, block: HostBlock) -> Self {
        Self {
            dtype,
            layout,
            state: TargetState::Fresh,
            id: NEXT_TARGET.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            domain: 0,
            donated: true,
            written: false,
            block: Some(block),
        }
    }

    pub(crate) fn caller(
        dtype: DType,
        layout: Layout,
        state: TargetState,
        _pool: HostPool,
    ) -> Self {
        Self {
            dtype,
            layout,
            state,
            id: NEXT_TARGET.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            domain: 0,
            donated: false,
            written: false,
            block: None,
        }
    }

    fn acquire(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.domain = 0;
        self.written = false;
    }
}

enum TargetKind<'a> {
    Fresh,
    Overwrite { tensor: &'a mut Tensor },
}

/// An exclusive destination supplied to a validated invocation.
///
/// ```
/// use tenferro_core::target::Target;
/// fn takes_target(_: &mut Target<'_>) {}
/// ```
pub struct Target<'a> {
    record: &'a mut TargetRecord,
    kind: TargetKind<'a>,
}

impl<'a> Target<'a> {
    pub(crate) fn fresh(record: &'a mut TargetRecord) -> Self {
        Self {
            record,
            kind: TargetKind::Fresh,
        }
    }

    pub(crate) fn overwrite(record: &'a mut TargetRecord, tensor: &'a mut Tensor) -> Self {
        Self {
            record,
            kind: TargetKind::Overwrite { tensor },
        }
    }

    /// Returns the validated target layout.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn layout<'a>(t: &'a Target<'a>) -> &'a tenferro_core::layout::Layout { t.layout() }
    /// ```
    pub fn layout(&self) -> &Layout {
        &self.record.layout
    }

    /// Returns the validated target dtype.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn dtype(t: &Target<'_>) -> tenferro_core::tensor::DType { t.dtype() }
    /// ```
    pub fn dtype(&self) -> DType {
        self.record.dtype
    }

    /// Returns whether this target is fresh and still exposes uninitialised
    /// elements.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fresh(t: &Target<'_>) -> bool { t.is_fresh() }
    /// ```
    pub fn is_fresh(&self) -> bool {
        matches!(self.kind, TargetKind::Fresh) && !self.record.donated
    }

    /// Returns whether this fresh target reuses a consumed input's storage.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn donated(t: &Target<'_>) -> bool { t.is_donated() }
    /// ```
    pub fn is_donated(&self) -> bool {
        self.record.donated
    }

    /// Returns the requested update mode visible to a kernel.
    ///
    /// A staged temporary is always presented as [`TargetMode::Overwrite`];
    /// only a natively supported combine exposes its coefficients.
    ///
    /// ```
    /// use tenferro_core::target::{Target, TargetMode};
    /// fn overwrite(t: &Target<'_>) -> bool { matches!(t.mode(), TargetMode::Overwrite) }
    /// ```
    pub fn mode(&self) -> TargetMode {
        match self.record.state {
            TargetState::NativeCombine { alpha, beta } => TargetMode::Combine { alpha, beta },
            _ => TargetMode::Overwrite,
        }
    }

    pub(crate) fn prepare_submission(&mut self, domain: u64, submission: u64) -> SubmissionToken {
        self.record.acquire();
        self.record.domain = domain;
        SubmissionToken {
            target: self.record.id,
            generation: self.record.generation,
            domain,
            submission,
        }
    }

    /// Acquires a write guard for a fresh target.
    ///
    /// # Errors
    /// Rejects a non-fresh target, a dtype mismatch, or shared storage.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn writes(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     let mut guard = t.acquire_fresh::<f64>()?;
    ///     guard.as_mut_slice()[0].write(1.0);
    ///     unsafe { guard.finish() };
    ///     Ok(())
    /// }
    /// ```
    pub fn acquire_fresh<T: Element>(&mut self) -> Result<FreshGuard<'_, 'a, T>, Error> {
        if !self.is_fresh() {
            return Err(Error::NotFresh);
        }
        if self.record.dtype != T::TYPE {
            return Err(TensorError::DType.into());
        }
        if self.record.block.is_none() {
            return Err(Error::Unsupported);
        }
        self.record.acquire();
        Ok(FreshGuard {
            target: self,
            marker: PhantomData,
        })
    }

    /// Acquires a write guard for an initialized caller destination or donation.
    ///
    /// # Errors
    /// Rejects a fresh target, a dtype mismatch, or storage that is shared or
    /// read-only (K3b).
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn writes(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     let mut guard = t.acquire_mut::<f64>()?;
    ///     guard.as_mut_slice()[0] = 1.0;
    ///     unsafe { guard.finish() };
    ///     Ok(())
    /// }
    /// ```
    pub fn acquire_mut<T: Element>(&mut self) -> Result<WriteGuard<'_, 'a, T>, Error> {
        if self.record.dtype != T::TYPE {
            return Err(TensorError::DType.into());
        }
        let _ = self.overwrite_slice::<T>()?;
        self.record.acquire();
        Ok(WriteGuard {
            target: self,
            marker: PhantomData,
        })
    }

    /// Initializes and updates a fresh target through one safe call.
    ///
    /// # Errors
    /// Rejects a dtype mismatch, allocation failure, or failed update.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn write(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     t.initialize(|_| 0_f64, |values| { values.fill(2.0); Ok(()) })
    /// }
    /// ```
    pub fn initialize<T: Element>(
        &mut self,
        mut value: impl FnMut(usize) -> T,
        update: impl FnOnce(&mut [T]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut guard = self.acquire_fresh::<T>()?;
        let slice = guard.as_mut_slice();
        for (index, slot) in slice.iter_mut().enumerate() {
            slot.write(value(index));
        }
        // SAFETY (K2): every backing element was just initialized above.
        let values = unsafe { guard.as_initialized_mut() };
        update(values)?;
        // SAFETY (K2): every logical element is initialized with a valid T.
        unsafe { guard.finish() };
        Ok(())
    }

    /// Finishes a device target after the engine enqueued all logical writes.
    ///
    /// # Errors
    /// Returns [`Error::WrongTarget`] for a token belonging to another target
    /// or with a zero or mismatched domain/submission, and [`Error::StaleToken`]
    /// for an earlier target acquisition generation.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn finish(t: &mut Target<'_>, token: tenferro_core::target::SubmissionToken)
    ///     -> Result<(), tenferro_core::op::Error> {
    ///     unsafe { t.finish_enqueued(token) }
    /// }
    /// ```
    /// # Safety
    /// The enqueued writes cover every logical element with valid values.
    pub unsafe fn finish_enqueued(&mut self, token: SubmissionToken) -> Result<(), Error> {
        if token.target != self.record.id {
            return Err(Error::WrongTarget);
        }
        if token.generation != self.record.generation || self.record.generation == 0 {
            return Err(Error::StaleToken);
        }
        if token.domain == 0 || token.submission == 0 || token.domain != self.record.domain {
            return Err(Error::WrongTarget);
        }
        self.record.written = true;
        Ok(())
    }

    fn fresh_slice<T: Element>(&mut self) -> Result<&mut [MaybeUninit<T>], Error> {
        if self.record.dtype != T::TYPE {
            return Err(TensorError::DType.into());
        }
        let span = self.record.layout.span().map_err(TensorError::from)?;
        let block = self.record.block.as_mut().ok_or(Error::Unsupported)?;
        // SAFETY (K2): the block was allocated for this dtype. Its elements
        // reach a tensor only after the kernel finished the target.
        Ok(unsafe { block.span_mut::<T>(span) }?)
    }

    fn overwrite_slice<T: Element>(&mut self) -> Result<&mut [T], Error> {
        if self.record.donated {
            let span = self.fresh_slice::<T>()?;
            // SAFETY (S2, S6): the donated operand's elements are initialised.
            return Ok(unsafe { &mut *(std::ptr::from_mut(span) as *mut [T]) });
        }
        let TargetKind::Overwrite { tensor } = &mut self.kind else {
            return Err(Error::NotInitialised);
        };
        Ok(tensor.initialised_span_mut::<T>()?)
    }
}

fn copy_logical<T: Element>(
    layout: &Layout,
    source: &[T],
    mut put: impl FnMut(usize, T),
) -> Result<(), Error> {
    let count = layout.element_count().expect("validated layout");
    if source.len() != count {
        return Err(Error::Shape);
    }
    let start = layout.span().map_err(TensorError::from)?.start;
    for (linear, &value) in source.iter().enumerate() {
        let index = layout.offset_at(linear).expect("validated layout") as usize - start;
        put(index, value);
    }
    Ok(())
}

/// Write guard over uninitialised fresh storage (K2).
///
/// ```
/// use tenferro_core::target::Target;
/// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
///     t.acquire_fresh::<f32>()?.fill(1.0);
///     Ok(())
/// }
/// ```
pub struct FreshGuard<'g, 'a, T: Element> {
    target: &'g mut Target<'a>,
    marker: PhantomData<T>,
}

impl<'g, 'a, T: Element> FreshGuard<'g, 'a, T> {
    /// Exposes the uninitialised elements of the compact target.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     let mut g = t.acquire_fresh::<f32>()?;
    ///     g.as_mut_slice()[0].write(1.0);
    ///     unsafe { g.finish() };
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Panics
    /// Panics if the guard no longer owns a fresh typed block (an internal
    /// invariant violation).
    pub fn as_mut_slice(&mut self) -> &mut [MaybeUninit<T>] {
        self.target
            .fresh_slice::<T>()
            .expect("guard owns a fresh typed block")
    }

    /// Views the elements as initialised after the caller has written all of
    /// them.
    ///
    /// # Safety
    /// Every element in the returned slice must have been initialised.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     let mut g = t.acquire_fresh::<f32>()?;
    ///     g.as_mut_slice()[0].write(1.0);
    ///     let values = unsafe { g.as_initialized_mut() };
    ///     values[0] += 1.0;
    ///     unsafe { g.finish() };
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Panics
    /// Panics if the guard no longer owns a fresh typed block (an internal
    /// invariant violation).
    pub unsafe fn as_initialized_mut(&mut self) -> &mut [T] {
        let slice = self
            .target
            .fresh_slice::<T>()
            .expect("guard owns a fresh typed block");
        // SAFETY: the caller guarantees every element is initialised.
        unsafe { &mut *(slice as *mut [MaybeUninit<T>] as *mut [T]) }
    }

    /// Declares full logical coverage with valid values (K2).
    ///
    /// # Safety
    /// Every logical element must be initialised with a valid `T`.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     let mut g = t.acquire_fresh::<f32>()?;
    ///     g.as_mut_slice()[0].write(1.0);
    ///     unsafe { g.finish() };
    ///     Ok(())
    /// }
    /// ```
    pub unsafe fn finish(self) {
        self.target.record.written = true;
    }

    /// Initializes every element with `value` and finishes the target.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     t.acquire_fresh::<f64>()?.fill(1.0);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Panics
    /// Panics if the target layout's element count or an element offset
    /// overflows (an internal invariant violation; layouts are validated when
    /// constructed).
    pub fn fill(self, value: T) {
        let mut guard = self;
        let layout = guard.target.record.layout.clone();
        let count = layout.element_count().expect("validated layout");
        let start = layout.span().expect("validated layout").start;
        let slice = guard.as_mut_slice();
        for linear in 0..count {
            let index = layout.offset_at(linear).expect("validated layout") as usize - start;
            slice[index].write(value);
        }
        // SAFETY (K2): every logical element was written above.
        unsafe { guard.finish() };
    }

    /// Copies compact logical values into the target and finishes it.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] when `source.len()` differs from the logical
    /// element count of the target layout.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     t.acquire_fresh::<f64>()?.copy_from(&[1.0])?;
    ///     Ok(())
    /// }
    /// ```
    pub fn copy_from(self, source: &[T]) -> Result<(), Error> {
        let mut guard = self;
        let layout = guard.target.record.layout.clone();
        copy_logical(&layout, source, |index, value| {
            guard.as_mut_slice()[index].write(value);
        })?;
        // SAFETY (K2): every logical element was written above.
        unsafe { guard.finish() };
        Ok(())
    }
}

/// Write guard over an initialized caller destination (K2, K3b).
///
/// ```
/// use tenferro_core::target::Target;
/// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
///     t.acquire_mut::<f32>()?.fill(1.0);
///     Ok(())
/// }
/// ```
pub struct WriteGuard<'g, 'a, T: Element> {
    target: &'g mut Target<'a>,
    marker: PhantomData<T>,
}

impl<'g, 'a, T: Element> WriteGuard<'g, 'a, T> {
    /// Exposes the span that the layout reaches, holes included, and nothing
    /// else of the allocation (K3). Element `i` of the slice is element
    /// `layout().span().start + i` of the storage.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     let mut g = t.acquire_mut::<f32>()?;
    ///     g.as_mut_slice()[0] = 1.0;
    ///     unsafe { g.finish() };
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Panics
    /// Panics if the guard no longer owns an exclusive writable slice (an
    /// internal invariant violation).
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.target
            .overwrite_slice::<T>()
            .expect("guard owns an exclusive writable slice")
    }

    /// Returns the validated destination layout.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn dims(t: &mut Target<'_>) -> Result<usize, tenferro_core::op::Error> {
    ///     Ok(t.acquire_mut::<f32>()?.layout().dims().len())
    /// }
    /// ```
    pub fn layout(&self) -> &Layout {
        &self.target.record.layout
    }

    /// Declares full logical coverage with valid values (K2).
    ///
    /// # Safety
    /// Every logical element must be written with a valid `T`.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     let mut g = t.acquire_mut::<f32>()?;
    ///     g.as_mut_slice()[0] = 1.0;
    ///     unsafe { g.finish() };
    ///     Ok(())
    /// }
    /// ```
    pub unsafe fn finish(self) {
        self.target.record.written = true;
    }

    /// Writes every logical element with `value` and finishes the target.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     t.acquire_mut::<f64>()?.fill(1.0);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Panics
    /// Panics if the target layout's element count or an element offset
    /// overflows (an internal invariant violation; layouts are validated when
    /// constructed).
    pub fn fill(self, value: T) {
        let mut guard = self;
        let layout = guard.target.record.layout.clone();
        let count = layout.element_count().expect("validated layout");
        let start = layout.span().expect("validated layout").start;
        let slice = guard.as_mut_slice();
        for linear in 0..count {
            let index = layout.offset_at(linear).expect("validated layout") as usize - start;
            slice[index] = value;
        }
        // SAFETY (K2): every logical element was written above.
        unsafe { guard.finish() };
    }

    /// Copies compact logical values into the target and finishes it.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] when `source.len()` differs from the logical
    /// element count of the target layout.
    ///
    /// ```
    /// use tenferro_core::target::Target;
    /// fn fills(t: &mut Target<'_>) -> Result<(), tenferro_core::op::Error> {
    ///     t.acquire_mut::<f64>()?.copy_from(&[1.0])?;
    ///     Ok(())
    /// }
    /// ```
    pub fn copy_from(self, source: &[T]) -> Result<(), Error> {
        let mut guard = self;
        let layout = guard.target.record.layout.clone();
        copy_logical(&layout, source, |index, value| {
            guard.as_mut_slice()[index] = value;
        })?;
        // SAFETY (K2): every logical element was written above.
        unsafe { guard.finish() };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_bind_target_and_generation() {
        let pool = HostPool::new(1024);
        let layout = Layout::compact(&[1]).unwrap();
        let mut first_record =
            TargetRecord::fresh_compact(DType::F32, layout.clone(), 1, pool.clone()).unwrap();
        let mut second_record = TargetRecord::fresh_compact(DType::F32, layout, 1, pool).unwrap();
        let mut first = Target::fresh(&mut first_record);
        let mut second = Target::fresh(&mut second_record);

        let first_token = first.prepare_submission(1, 1);
        let second_token = second.prepare_submission(1, 1);
        assert!(matches!(
            unsafe { first.finish_enqueued(second_token) },
            Err(Error::WrongTarget)
        ));
        assert!(unsafe { first.finish_enqueued(first_token) }.is_ok());

        let _new = first.prepare_submission(1, 2);
        assert!(matches!(
            unsafe { first.finish_enqueued(first_token) },
            Err(Error::StaleToken)
        ));
    }
}
