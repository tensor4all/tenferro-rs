use std::alloc::Layout;
use std::cell::Cell;
use std::fmt;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;

use strided_basic::StridedViewMut;
use tenferro_tensor::{
    validate::checked_shape_product, IntoShapeVec, Placement, ShapeVec, StorageBuffer, TensorRank,
    TypedTensor,
};

use crate::buffer_pool::{BufferPool, PoolScalar, UninitStorage};
use crate::{Error, Result};

thread_local! {
    static INJECTIVITY_VALIDATIONS: Cell<u64> = const { Cell::new(0) };
    static FIRST_TOUCH_PASSES: Cell<u64> = const { Cell::new(0) };
}

/// Minimum bytes of pages assigned to one first-touch task.
const FIRST_TOUCH_MIN_TASK_BYTES: usize = 256 * 1024;

fn first_touch_grain(pages: usize, page: usize, budget: usize) -> NonZeroUsize {
    let per_participant = pages.div_ceil(budget.max(1)).max(1);
    let min_task_pages = FIRST_TOUCH_MIN_TASK_BYTES.div_ceil(page.max(1)).max(1);
    NonZeroUsize::new(per_participant.max(min_task_pages)).expect("grain is at least one page")
}

/// Number of parallel first-touch passes started on this thread.
///
/// Test and benchmark instrumentation for tenferro-rs#3527; not stable API.
#[doc(hidden)]
#[must_use]
pub fn first_touch_count() -> u64 {
    FIRST_TOUCH_PASSES.with(Cell::get)
}

/// Record one destination-layout injectivity validation pass on this thread
/// (tenferro-rs#2874 stage 3).
#[doc(hidden)]
pub fn count_injectivity_validation() {
    INJECTIVITY_VALIDATIONS.with(|count| count.set(count.get() + 1));
}

/// Number of destination-layout injectivity validation passes recorded on this
/// thread (tenferro-rs#2874 stage 3).
#[doc(hidden)]
#[must_use]
pub fn injectivity_validation_count() -> u64 {
    INJECTIVITY_VALIDATIONS.with(Cell::get)
}

fn checked_compact_strides(shape: &[usize]) -> Result<tenferro_tensor::StrideVec> {
    // Inline for common ranks: the output lease is taken on every allocated op.
    let mut strides = tenferro_tensor::StrideVec::with_capacity(shape.len());
    let mut stride = 1isize;
    for &dim in shape {
        strides.push(stride);
        let dim = isize::try_from(dim).map_err(|_| {
            Error::invalid_argument("pooled_uninit_output", "shape", "dimension exceeds isize")
        })?;
        stride = stride.checked_mul(dim).ok_or_else(|| {
            Error::invalid_argument("pooled_uninit_output", "shape", "compact stride overflow")
        })?;
    }
    Ok(strides)
}

/// Owns a pooled full-overwrite destination until initialization is proven.
///
/// This type is public because `tenferro-cpu` is a sibling crate and must use
/// the same canonical owner; `pub(crate)` would prevent that cross-crate
/// ownership. Before the unsafe completion handoff, callers receive only
/// `MaybeUninit` storage. The hostbuf lease retains only the pool return state,
/// so outstanding destinations remain usable across threads even after the
/// original pool shuts down.
///
/// # Examples
///
/// ```
/// use tenferro_cpu_basic::{buffer_pool::BufferPool, PooledUninitOutput};
/// let pool = BufferPool::new();
/// let mut output = PooledUninitOutput::<i32>::new(&pool, vec![2])?;
/// for slot in output.as_uninit_slice_mut() {
///     slot.write(3);
/// }
/// // SAFETY: the loop initializes every logical destination element.
/// let tensor = unsafe { output.assume_init_recycled() }?;
/// assert_eq!(tensor.as_slice()?, &[3, 3]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub struct PooledUninitOutput<T: PoolScalar> {
    shape: ShapeVec,
    strides: tenferro_tensor::StrideVec,
    storage: Option<UninitStorage<T>>,
    byte_len: usize,
}

impl<T: PoolScalar> fmt::Debug for PooledUninitOutput<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PooledUninitOutput")
            .field("shape", &self.shape)
            .field("byte_len", &self.byte_len)
            .finish_non_exhaustive()
    }
}

impl<T: PoolScalar> PooledUninitOutput<T> {
    /// Creates a compact, pooled full-overwrite destination.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::{buffer_pool::BufferPool, PooledUninitOutput};
    /// let mut pool = BufferPool::new();
    /// let output = PooledUninitOutput::<f32>::new(&pool, vec![2, 3]).unwrap();
    /// drop(output);
    /// ```
    /// # Errors
    /// Returns `Error::Validation` for shape-product, layout, or stride
    /// validation failures, or `Error::BackendSource` if allocation
    /// reservation fails. No pool accounting is changed before validation.
    pub fn new(pool: &BufferPool, shape: impl IntoShapeVec) -> Result<Self> {
        let shape = shape.into_shape_vec();
        let len = checked_shape_product("pooled_uninit_output", "shape", &shape)?;
        let layout = Layout::array::<T>(len).map_err(|_| {
            Error::invalid_argument(
                "pooled_uninit_output",
                "shape",
                "element byte layout exceeds allocation limits",
            )
        })?;
        let byte_len = layout.size();
        let strides = checked_compact_strides(&shape)?;
        let storage = <T as crate::buffer_pool::private::Sealed>::pool_acquire_uninit(pool, len)?;
        Ok(Self {
            shape,
            strides,
            storage: Some(storage),
            byte_len,
        })
    }

    /// Creates a compact, pooled full-overwrite destination from metadata that
    /// was already validated at light-kernel build time (tenferro-rs#2874 stage 3).
    ///
    /// # Safety
    ///
    /// `shape`, `strides`, `len`, and `byte_len` must be consistent compact
    /// column-major metadata for `T` (`len == product(shape)`,
    /// `strides == col_major_strides(shape)`, `byte_len == len * size_of::<T>()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendSource`] if pool reservation fails.
    pub unsafe fn new_prevalidated(
        pool: &BufferPool,
        shape: ShapeVec,
        strides: tenferro_tensor::StrideVec,
        len: usize,
        byte_len: usize,
    ) -> Result<Self> {
        debug_assert_eq!(
            checked_shape_product("pooled_uninit_output", "shape", &shape).ok(),
            Some(len)
        );
        debug_assert_eq!(
            checked_compact_strides(&shape).ok().as_ref(),
            Some(&strides)
        );
        debug_assert_eq!(
            Layout::array::<T>(len).ok().map(|layout| layout.size()),
            Some(byte_len)
        );
        let storage = <T as crate::buffer_pool::private::Sealed>::pool_acquire_uninit(pool, len)?;
        Ok(Self {
            shape,
            strides,
            storage: Some(storage),
            byte_len,
        })
    }

    /// Whether the destination storage was freshly allocated for this output.
    #[cfg(test)]
    pub(crate) fn is_fresh(&self) -> bool {
        self.storage.as_ref().is_some_and(UninitStorage::is_fresh)
    }

    /// Touch each page of a fresh large contraction destination once, split
    /// over the workers of `exec`.
    ///
    /// This pass is for contraction outputs only: `reduction_depth` is the
    /// product of the contracted extents, and a destination at or below 64 is
    /// skipped. Elementwise and other ops never call this method. Memory
    /// returned from the pool is not touched, nor are destinations below
    /// `TENFERRO_FIRST_TOUCH_MIN_BYTES` (1 MiB by default), a mode that
    /// disables touching, or a serial `exec` (budget 1); with a serial budget
    /// the caller's own kernel writes fault the pages. When the touch runs,
    /// the pages are split into contiguous ranges, one per participant
    /// (threadteam's `for_ranges` assigns contiguous chunks), with a floor of
    /// 256 KiB per task, which matches how the kernels partition their output.
    /// On a multi-node host the
    /// per-NUMA-node engines pin their workers to one node, so first touch
    /// places each engine's output on that node; a single engine spanning
    /// nodes places each worker's pages on the worker's own node. When the
    /// selected mode asks for it, `madvise(MADV_HUGEPAGE)` is applied before
    /// the touch; the default mode is touch without madvise.
    ///
    /// Only one byte per OS page intersecting the allocation is written: that
    /// is enough to fault the page mapping, while the kernel fills the rest.
    /// This assumes the kernel later partitions its output across the same
    /// participants in the same contiguous ranges as `for_ranges`; kernels
    /// whose output partitioning differs (for example a blocked
    /// `dot_general`) may fault some pages on another thread, so first-touch
    /// placement is best effort for those paths.
    #[doc(hidden)]
    pub fn touch_fresh_pages(&mut self, exec: &mut threadteam::Exec<'_>, reduction_depth: usize) {
        let Some(storage) = self.storage.as_mut() else {
            return;
        };
        if !storage.is_fresh()
            || self.byte_len == 0
            || reduction_depth <= crate::buffer_pool::FIRST_TOUCH_MIN_DEPTH
        {
            return;
        }
        let min_bytes = crate::buffer_pool::first_touch_min_bytes();
        if self.byte_len < min_bytes {
            return;
        }
        if exec.budget().get() < 2 {
            return;
        }
        let mode = crate::buffer_pool::first_touch_mode();
        if mode.madvise {
            crate::buffer_pool::madvise_hugepage(storage.as_bytes_mut());
        }
        if !mode.touch {
            return;
        }
        let bytes = storage.as_bytes_mut();
        let len = bytes.len();
        let page = crate::buffer_pool::page_size();
        assert!(page > 0, "OS page size must be positive");
        let base_addr = bytes.as_mut_ptr() as usize;
        let offset_in_page = base_addr % page;
        let pages = len
            .checked_add(offset_in_page)
            .expect("allocation span exceeds address space")
            .div_ceil(page);
        if pages == 0 {
            return;
        }
        #[derive(Clone, Copy)]
        struct SyncPtr(*mut MaybeUninit<u8>);
        // SAFETY: the pages are partitioned across the tasks; each task writes
        // only its own page offsets.
        unsafe impl Send for SyncPtr {}
        unsafe impl Sync for SyncPtr {}
        impl SyncPtr {
            /// # Safety
            /// `offset` must be within the allocation and unique to this task.
            unsafe fn touch(self, offset: usize) {
                // SAFETY: forwarded caller contract.
                unsafe { (*self.0.add(offset)).write(0) };
            }
        }
        let base = SyncPtr(bytes.as_mut_ptr());
        FIRST_TOUCH_PASSES.with(|count| count.set(count.get() + 1));
        let grain = first_touch_grain(pages, page, exec.budget().get());
        exec.reborrow().for_ranges(pages, grain, move |range| {
            for page_index in range {
                let offset = if page_index == 0 {
                    0
                } else {
                    page_index.checked_mul(page).expect("page offset overflow") - offset_in_page
                };
                // SAFETY: `offset < len` for every page in `0..pages`, and
                // each offset belongs to exactly one task's range.
                unsafe { base.touch(offset) };
            }
        });
    }

    /// Borrows the destination as `MaybeUninit` elements.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::{buffer_pool::BufferPool, PooledUninitOutput};
    /// let mut pool = BufferPool::new();
    /// let mut output = PooledUninitOutput::<i32>::new(&pool, vec![1]).unwrap();
    /// output.as_uninit_slice_mut()[0].write(7);
    /// ```
    pub fn as_uninit_slice_mut(&mut self) -> &mut [MaybeUninit<T>] {
        self.storage
            .as_mut()
            .expect("a live pooled output owns its storage")
            .as_mut_slice()
    }

    /// Borrows the validated compact destination for typed uninitialized kernels.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::{buffer_pool::BufferPool, PooledUninitOutput};
    /// let mut pool = BufferPool::new();
    /// let mut output = PooledUninitOutput::<f32>::new(&pool, vec![2]).unwrap();
    /// let view = output.as_uninit_view_mut().unwrap();
    /// assert_eq!(view.dims(), &[2]);
    /// ```
    /// # Errors
    /// Returns `Error::BackendSource` if validated strided-view metadata is
    /// rejected.
    pub fn as_uninit_view_mut(&mut self) -> Result<StridedViewMut<'_, MaybeUninit<T>>> {
        count_injectivity_validation();
        let shape = &self.shape;
        let strides = &self.strides;
        let storage = self
            .storage
            .as_mut()
            .expect("a live pooled output owns its storage");
        let data = storage.as_mut_slice();
        StridedViewMut::new(data, shape, strides, 0)
            .map_err(|err| Error::backend_source("pooled_uninit_output", err))
    }

    /// Borrows the prevalidated compact destination without re-running bounds
    /// or injectivity checks (tenferro-rs#2874 stage 3).
    ///
    /// # Safety
    ///
    /// `self.shape` and `self.strides` must be valid compact column-major
    /// metadata covering `self.data.len()`.
    pub unsafe fn as_uninit_view_mut_unchecked(&mut self) -> StridedViewMut<'_, MaybeUninit<T>> {
        let shape = &self.shape;
        let strides = &self.strides;
        let storage = self
            .storage
            .as_mut()
            .expect("a live pooled output owns its storage");
        let data = storage.as_mut_slice();
        // SAFETY: caller proved compact metadata matches `data.len()`.
        unsafe { StridedViewMut::new_unchecked(data, shape, strides, 0) }
    }

    /// Returns the backing bytes for erased uninitialized kernel descriptors.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::{buffer_pool::BufferPool, PooledUninitOutput};
    /// let mut pool = BufferPool::new();
    /// let mut output = PooledUninitOutput::<i32>::new(&pool, vec![1]).unwrap();
    /// assert_eq!(output.as_uninit_bytes_mut().len(), 4);
    /// ```
    pub fn as_uninit_bytes_mut(&mut self) -> &mut [std::mem::MaybeUninit<u8>] {
        self.storage
            .as_mut()
            .expect("a live pooled output owns its storage")
            .as_bytes_mut()
    }

    /// Converts the allocation after a successful full-overwrite kernel.
    ///
    /// # Safety
    /// Every logical element must have been initialized by the completed kernel.
    /// The kernel must have completed all validation before writing, and must
    /// not retain any destination view after returning.
    /// Successful completion transfers the checkout's return target to the
    /// initialized tensor; the pool lock is held only for brief bookkeeping.
    /// Finish a fully initialized ranked output while retaining its pool recycler.
    ///
    /// # Safety
    /// Every logical element must have been initialized and no writer may retain
    /// the output view.
    ///
    /// # Errors
    /// Returns `Error::Validation` with `ValidationError::RankMismatch` if the
    /// checked output metadata cannot be represented by the rank `R`.
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::{buffer_pool::BufferPool, PooledUninitOutput};
    /// use tenferro_tensor::Rank;
    /// let mut pool = BufferPool::new();
    /// let mut output = PooledUninitOutput::<i32>::new(&pool, vec![1]).unwrap();
    /// output.as_uninit_slice_mut()[0].write(7);
    /// // SAFETY: the preceding write initializes every logical destination element.
    /// let tensor = unsafe { output.assume_init_as_recycled::<Rank<1>>() }.unwrap();
    /// assert_eq!(tensor.as_slice().unwrap(), &[7]);
    /// ```
    pub unsafe fn assume_init_as_recycled<R: TensorRank>(self) -> Result<TypedTensor<T, R>> {
        // SAFETY: the caller guarantees complete initialization.
        unsafe { self.finish() }
    }

    /// Transfer a fully initialized output with automatic original-pool return.
    /// The pool return state is retained only by the lease; dropping the pool
    /// first frees later outputs normally. Dropping an output never acquires a
    /// CPU session lock.
    ///
    /// # Safety
    /// Every logical element must be initialized and no kernel may retain a
    /// destination view.
    ///
    /// # Errors
    /// Returns [`Error::Validation`] if the output shape and initialized buffer
    /// length disagree, or [`Error::RuntimeState`] if the allocator cannot
    /// construct the host buffer. Shape conversion failures retain their typed
    /// source as [`Error::BackendSource`].
    ///
    /// # Examples
    /// ```
    /// use tenferro_cpu_basic::{buffer_pool::BufferPool, PooledUninitOutput};
    /// let mut pool = BufferPool::new();
    /// let mut output = PooledUninitOutput::<f64>::new(&pool, vec![2])?;
    /// output.as_uninit_slice_mut()[0].write(2.0);
    /// output.as_uninit_slice_mut()[1].write(3.0);
    /// // SAFETY: every element has been initialized.
    /// let tensor = unsafe { output.assume_init_recycled() }?;
    /// assert_eq!(tensor.as_slice()?, &[2.0, 3.0]);
    /// drop(tensor);
    /// assert_eq!(pool.len(), 1);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub unsafe fn assume_init_recycled(self) -> Result<TypedTensor<T>> {
        // SAFETY: the caller guarantees complete initialization.
        unsafe { self.finish() }
    }

    unsafe fn finish<R: TensorRank>(mut self) -> Result<TypedTensor<T, R>> {
        let shape = R::shape_from_vec(std::mem::take(&mut self.shape))
            .map_err(|err| Error::backend_source("pooled_uninit_output", err))?;
        let storage = self
            .storage
            .take()
            .expect("a live pooled output owns its storage");
        // SAFETY: caller proves full initialization before this handoff, and a
        // shape/rank failure above returned raw storage to its return target
        // without forming a typed element.
        let buffer = unsafe { storage.into_host_buffer() };
        TypedTensor::from_buffer_col_major(shape, StorageBuffer::Host(buffer), Placement::default())
    }
}

#[cfg(test)]
mod tests;
