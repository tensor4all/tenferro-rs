//! Element geometry independent of storage and dtype (T6).

use std::{ops::Range, sync::Arc};

use crate::inline::Slots;

use strided_view::{RawStridedMut, RawStridedRef};
use thiserror::Error;

/// A layout cannot describe a valid range of element indices.
///
/// # Examples
///
/// ```
/// use tenferro_core::layout::{Layout, LayoutError};
/// assert_eq!(Layout::new(&[2], &[], 0), Err(LayoutError::RankMismatch));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum LayoutError {
    /// Shape and strides have different ranks.
    #[error("shape and stride ranks differ")]
    RankMismatch,
    /// The geometry overflows the signed index space or reaches a negative index.
    #[error("layout exceeds the signed element index space")]
    IndexRange,
    /// A transpose permutation is not a permutation of the axes, or a
    /// broadcast maps two axes to one.
    #[error("invalid axis permutation")]
    Permutation,
    /// An axis, range or step does not fit the shape.
    #[error("axis, range or step does not fit the shape")]
    Bounds,
    /// The new shape cannot describe the same elements in place.
    #[error("the new shape cannot describe the same elements in place")]
    Reshape,
}

/// Shape, signed element strides and an offset relative to the backing slice.
///
/// # Examples
///
/// ```
/// use tenferro_core::layout::Layout;
/// let reversed = Layout::new(&[3], &[-1], 2)?;
/// assert_eq!(reversed.span(), 0..3);
/// # Ok::<(), tenferro_core::layout::LayoutError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    offset: isize,
    /// Enclosing range of the reachable element indices.
    start: usize,
    end: usize,
    /// Number of logical elements.
    count: usize,
    /// See [`Layout::is_contiguous`].
    contiguous: bool,
    axes: Axes,
}

/// Extents and strides. A plain struct and not an enum, so that the compiler
/// copies and builds it field by field in its final place.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Axes {
    rank: usize,
    /// Extents and strides of up to 8 axes; unused entries are zero.
    dims: [usize; 8],
    strides: [isize; 8],
    /// Beyond 8 axes one shared allocation: all extents, then the
    /// bit-preserved strides.
    spill: Option<Arc<[usize]>>,
}

impl Axes {
    const NONE: Self = Self {
        rank: 0,
        dims: [0; 8],
        strides: [0; 8],
        spill: None,
    };

    fn from_slices(dims: &[usize], strides: &[isize]) -> Self {
        let rank = dims.len();
        if rank > 8 {
            let axes: Vec<_> = dims.iter().copied().zip(strides.iter().copied()).collect();
            return Self::spilled(&axes);
        }
        let mut axes = Self { rank, ..Self::NONE };
        axes.dims[..rank].copy_from_slice(dims);
        axes.strides[..rank].copy_from_slice(strides);
        axes
    }

    fn spilled(axes: &[(usize, isize)]) -> Self {
        let dims = axes.iter().map(|&(dim, _)| dim);
        let strides = axes.iter().map(|&(_, stride)| stride.cast_unsigned());
        Self {
            rank: axes.len(),
            spill: Some(dims.chain(strides).collect()),
            ..Self::NONE
        }
    }

    #[inline]
    fn dims(&self) -> &[usize] {
        if self.rank <= 8 {
            return &self.dims[..self.rank];
        }
        match &self.spill {
            Some(data) => &data[..self.rank],
            None => &[],
        }
    }

    #[inline]
    fn strides(&self) -> &[isize] {
        match &self.spill {
            None => &self.strides[..self.rank],
            Some(data) => {
                let words = &data[self.rank..];
                // SAFETY (T6): the second half was filled from isize bit
                // patterns; usize and isize have identical size and alignment.
                unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<isize>(), words.len()) }
            }
        }
    }
}

impl Layout {
    /// Checks rank and reachable element indices, but not the backing length.
    ///
    /// # Errors
    /// Returns [`LayoutError::RankMismatch`] when shape and stride ranks
    /// differ, or [`LayoutError::IndexRange`] on index overflow or a negative
    /// reachable index.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert!(Layout::new(&[2], &[-1], 0).is_err());
    /// ```
    pub fn new(dims: &[usize], strides: &[isize], offset: isize) -> Result<Self, LayoutError> {
        let span = span(dims, strides, offset)?;
        let count = dims
            .iter()
            .try_fold(1_usize, |count, &dim| count.checked_mul(dim))
            .filter(|&count| isize::try_from(count).is_ok());
        let count = if dims.contains(&0) { Some(0) } else { count };
        Ok(Self {
            offset,
            start: span.start,
            end: span.end,
            count: count.ok_or(LayoutError::IndexRange)?,
            contiguous: is_contiguous(dims, strides),
            axes: Axes::from_slices(dims, strides),
        })
    }

    /// Constructs an offset-zero, column-major layout.
    ///
    /// # Errors
    /// Returns [`LayoutError::IndexRange`] if a dimension does not fit in
    /// `isize` or the compact stride product has an index overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::compact(&[2, 3]).unwrap().strides(), &[1, 2]);
    /// ```
    pub fn compact(dims: &[usize]) -> Result<Self, LayoutError> {
        Self::compact_with(dims.len(), |axis| dims[axis])
    }

    fn compact_with(rank: usize, extent: impl Fn(usize) -> usize) -> Result<Self, LayoutError> {
        let mut layout = Self::scalar();
        layout.set_compact(rank, extent)?;
        Ok(layout)
    }

    /// The compact layout of a scalar.
    #[inline]
    pub(crate) const fn scalar() -> Self {
        Self {
            offset: 0,
            start: 0,
            end: 1,
            count: 1,
            contiguous: true,
            axes: Axes::NONE,
        }
    }

    /// Gives a layout that is still [`scalar`](Self::scalar) the compact
    /// geometry of `rank` axes, in place. After an error it is unspecified but
    /// valid.
    #[inline]
    pub(crate) fn set_compact(
        &mut self,
        rank: usize,
        extent: impl Fn(usize) -> usize,
    ) -> Result<(), LayoutError> {
        debug_assert_eq!(*self, Self::scalar());
        let mut step = 1_isize;
        let mut empty = false;
        let mut next = |axis| -> Result<(usize, isize), LayoutError> {
            let (dim, stride) = (extent(axis), step);
            let signed = isize::try_from(dim).map_err(|_| LayoutError::IndexRange)?;
            empty |= dim == 0;
            step = step.checked_mul(signed).ok_or(LayoutError::IndexRange)?;
            Ok((dim, stride))
        };
        if rank <= 8 {
            for axis in 0..rank {
                (self.axes.dims[axis], self.axes.strides[axis]) = next(axis)?;
            }
            self.axes.rank = rank;
        } else {
            let axes = (0..rank).map(next).collect::<Result<Vec<_>, _>>()?;
            self.axes = Axes::spilled(&axes);
        }
        self.count = step.unsigned_abs();
        self.end = self.count;
        Ok(())
    }

    /// Returns whether this is the offset-zero column-major compact layout.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert!(Layout::compact(&[2, 3]).unwrap().is_compact());
    /// assert!(!Layout::new(&[2], &[2], 0).unwrap().is_compact());
    /// ```
    #[inline]
    pub fn is_compact(&self) -> bool {
        self.offset == 0 && self.is_contiguous()
    }

    /// Whether the elements follow each other in column-major order from the
    /// offset on. The stride of an axis with one element does not matter.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert!(Layout::new(&[2, 1, 3], &[1, 7, 2], 4).unwrap().is_contiguous());
    /// assert!(!Layout::new(&[2, 3], &[3, 1], 0).unwrap().is_contiguous());
    /// ```
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.contiguous
    }

    /// Whether the elements of two layouts of equal extents lie in the same
    /// order without gaps, so that the spans of both can be walked side by side.
    /// `other` repeats no element.
    #[inline]
    pub(crate) fn is_dense_like(&self, other: &Self) -> bool {
        // With equal strides neither layout repeats an element, so a span that
        // has as many places as elements has no gap.
        self.contiguous && other.contiguous
            || self.end - self.start == self.count && self.strides() == other.strides()
    }

    /// Returns the logical extents, one per axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::compact(&[3]).unwrap().dims(), &[3]);
    /// ```
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.axes.dims()
    }

    /// Rank and the inline extents. Unused ones are zero, and so are all of
    /// them beyond 8 axes.
    #[inline]
    pub(crate) fn inline_dims(&self) -> (usize, &[usize; 8]) {
        (self.axes.rank, &self.axes.dims)
    }

    /// Returns signed strides in elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::new(&[2], &[0], 0).unwrap().strides(), &[0]);
    /// ```
    #[inline]
    pub fn strides(&self) -> &[isize] {
        self.axes.strides()
    }

    /// Returns the backing index of the logical origin.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::new(&[2], &[-1], 1).unwrap().offset(), 1);
    /// ```
    #[inline]
    pub fn offset(&self) -> isize {
        self.offset
    }

    /// Returns the layout with axes reordered by `perm`.
    ///
    /// # Errors
    /// Returns [`LayoutError::Permutation`] unless `perm` is a permutation of
    /// `0..rank`, or [`LayoutError::IndexRange`] if the reordered geometry
    /// overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let transposed = Layout::compact(&[2, 3]).unwrap().transpose(&[1, 0]).unwrap();
    /// assert_eq!(transposed.dims(), &[3, 2]);
    /// assert_eq!(transposed.strides(), &[2, 1]);
    /// ```
    pub fn transpose(&self, perm: &[usize]) -> Result<Self, LayoutError> {
        let rank = self.axes.rank;
        let mut seen = vec![false; rank];
        if perm.len() != rank
            || perm
                .iter()
                .any(|&axis| axis >= rank || std::mem::replace(&mut seen[axis], true))
        {
            return Err(LayoutError::Permutation);
        }
        Ok(self.with_axes(
            perm.iter()
                .map(|&axis| (self.dims()[axis], self.strides()[axis])),
        ))
    }

    /// Reverses the order of the axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let t = Layout::compact(&[2, 3]).unwrap().reversed();
    /// assert_eq!((t.dims(), t.strides()), (&[3, 2][..], &[2, 1][..]));
    /// ```
    pub fn reversed(&self) -> Self {
        let axes = self
            .dims()
            .iter()
            .copied()
            .zip(self.strides().iter().copied());
        self.with_axes(axes.rev())
    }

    /// The same offset with other axes, whose span the caller has bounded.
    fn with_axes(&self, axes: impl Iterator<Item = (usize, isize)>) -> Self {
        let (dims, strides): (Vec<_>, Vec<_>) = axes.unzip();
        Self {
            contiguous: is_contiguous(&dims, &strides),
            axes: Axes::from_slices(&dims, &strides),
            ..*self
        }
    }

    /// Describes the same contiguous elements with other dims.
    ///
    /// # Errors
    /// Returns [`LayoutError::Reshape`] when the element counts differ or the
    /// elements are not contiguous, and [`LayoutError::IndexRange`] on
    /// overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::compact(&[2, 3]).unwrap();
    /// assert_eq!(layout.reshape(&[6]).unwrap().dims(), &[6]);
    /// assert!(layout.reversed().reshape(&[6]).is_err());
    /// ```
    pub fn reshape(&self, dims: &[usize]) -> Result<Self, LayoutError> {
        let new = Self::compact(dims)?;
        if new.count != self.count || !self.contiguous {
            return Err(LayoutError::Reshape);
        }
        Ok(Self {
            offset: self.offset,
            start: self.start,
            end: self.end,
            ..new
        })
    }

    /// Selects every `step`-th element of `range` on one axis. A negative step
    /// walks from the end of the range to its start.
    ///
    /// # Errors
    /// Returns [`LayoutError::Bounds`] for an axis, range or step that does
    /// not fit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::compact(&[5]).unwrap();
    /// let odd = layout.slice(0, 1..5, 2).unwrap();
    /// assert_eq!((odd.dims()[0], odd.strides()[0], odd.offset()), (2, 2, 1));
    /// let reversed = layout.slice(0, 0..5, -1).unwrap();
    /// assert_eq!((reversed.strides()[0], reversed.offset()), (-1, 4));
    /// ```
    pub fn slice(
        &self,
        axis: usize,
        range: Range<usize>,
        step: isize,
    ) -> Result<Self, LayoutError> {
        let extent = *self.dims().get(axis).ok_or(LayoutError::Bounds)?;
        if step == 0 || range.start > range.end || range.end > extent {
            return Err(LayoutError::Bounds);
        }
        let count = range.len().div_ceil(step.unsigned_abs());
        let mut dims = self.dims().to_vec();
        let mut strides = self.strides().to_vec();
        dims[axis] = count;
        if dims.contains(&0) {
            // No element is reached, so the offset stays inside the storage.
            strides[axis] = 0;
            return Self::new(&dims, &strides, self.offset);
        }
        let first = if step > 0 { range.start } else { range.end - 1 };
        let index = |a: isize, b: isize| a.checked_mul(b).ok_or(LayoutError::IndexRange);
        let offset = index(strides[axis], first as isize)?
            .checked_add(self.offset)
            .ok_or(LayoutError::IndexRange)?;
        // The stride of a single element is never applied.
        strides[axis] = if count == 1 {
            0
        } else {
            index(strides[axis], step)?
        };
        Self::new(&dims, &strides, offset)
    }

    /// Repeats elements along new or unit axes. Input axis `i` becomes output
    /// axis `axes[i]`, and its extent is 1 or that of the output axis.
    ///
    /// # Errors
    /// Returns [`LayoutError::RankMismatch`] unless `axes` names one axis per
    /// input axis, [`LayoutError::Permutation`] if it names one twice, and
    /// [`LayoutError::Bounds`] if an axis or extent does not fit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let row = Layout::compact(&[3]).unwrap();
    /// let matrix = row.broadcast_in_dim(&[2, 3], &[1]).unwrap();
    /// assert_eq!(matrix.strides(), &[0, 1]);
    /// ```
    pub fn broadcast_in_dim(&self, dims: &[usize], axes: &[usize]) -> Result<Self, LayoutError> {
        if axes.len() != self.dims().len() {
            return Err(LayoutError::RankMismatch);
        }
        let mut strides = vec![0; dims.len()];
        let mut seen = vec![false; dims.len()];
        for ((&axis, &extent), &stride) in axes.iter().zip(self.dims()).zip(self.strides()) {
            let target = *dims.get(axis).ok_or(LayoutError::Bounds)?;
            if std::mem::replace(&mut seen[axis], true) {
                return Err(LayoutError::Permutation);
            }
            if extent == target {
                strides[axis] = stride;
            } else if extent != 1 {
                return Err(LayoutError::Bounds);
            }
        }
        Self::new(dims, &strides, self.offset)
    }

    /// Returns the enclosing range of reachable element indices, including holes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::new(&[2], &[3], 1).unwrap().span(), 1..5);
    /// ```
    #[inline]
    pub fn span(&self) -> Range<usize> {
        self.start..self.end
    }

    /// Returns whether distinct logical indices reach distinct element positions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert!(Layout::new(&[2, 2], &[1, 2], 0).unwrap().is_injective());
    /// assert!(!Layout::new(&[2, 2], &[1, 1], 0).unwrap().is_injective());
    /// ```
    pub fn is_injective(&self) -> bool {
        self.is_contiguous() || strided_view::is_injective_layout(self.dims(), self.strides())
    }

    #[inline]
    pub(crate) fn element_count(&self) -> usize {
        self.count
    }

    /// Storage offsets of the elements in column-major order of the indices.
    pub(crate) fn offsets(&self) -> Offsets<'_> {
        let mut index = Slots::new();
        for _ in self.dims() {
            index.push(0);
        }
        Offsets {
            layout: self,
            index,
            offset: self.offset,
            left: self.count,
        }
    }

    /// Borrows an initialised host slice as a checked strided descriptor.
    ///
    /// # Errors
    /// Returns a `StridedError` when the layout is invalid for the slice or its
    /// reachable span is out of bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::new(&[2], &[-1], 1).unwrap();
    /// assert_eq!(layout.raw_ref(&[1, 2]).unwrap().offset(), 1);
    /// ```
    #[inline]
    pub fn raw_ref<'a, T>(&'a self, data: &'a [T]) -> strided_view::Result<RawStridedRef<'a, T>> {
        if self.count != 0 && self.end > data.len() {
            return Err(strided_view::StridedError::OffsetOverflow);
        }
        // INVARIANT: `Layout` validated `dims`/`strides`/`offset` at
        // construction (`Layout::new`/`set_compact`), so every reachable index
        // lies in `self.start..self.end` (empty when `self.count == 0`), and
        // `self.end <= data.len()` above bounds all reachable indices.
        // SAFETY: every index reachable by `dims`/`strides` from `offset` lies
        // inside `data`.
        Ok(unsafe {
            RawStridedRef::new_unchecked(data, self.dims(), self.strides(), self.offset)
        })
    }

    /// Describes `data`, the elements of `self.span()`.
    #[inline]
    pub(crate) fn raw_span_ref<'a, T>(
        &'a self,
        data: &'a [T],
    ) -> strided_view::Result<RawStridedRef<'a, T>> {
        if self.count != 0 && self.end - self.start > data.len() {
            return Err(strided_view::StridedError::OffsetOverflow);
        }
        // INVARIANT: `Layout` validated every reachable index in
        // `self.start..self.end` with `0 <= self.start <= self.offset`, so
        // shifting by `self.start` places every reachable index in
        // `0..(self.end - self.start) <= data.len()`.
        // SAFETY: every index reachable by `dims`/`strides` from
        // `self.offset - self.start` lies inside `data`.
        Ok(unsafe {
            RawStridedRef::new_unchecked(
                data,
                self.dims(),
                self.strides(),
                self.offset - self.start as isize,
            )
        })
    }

    /// The mutable counterpart of [`Self::raw_span_ref`].
    #[inline]
    pub(crate) fn raw_span_mut<'a, T>(
        &'a self,
        data: &'a mut [T],
    ) -> strided_view::Result<RawStridedMut<'a, T>> {
        if self.count != 0 && self.end - self.start > data.len() {
            return Err(strided_view::StridedError::OffsetOverflow);
        }
        // INVARIANT: as `raw_span_ref` above; callers (`HostMutGuard::raw` and
        // `target::replay`) hold exclusive access over an injective layout.
        // SAFETY: every index reachable by `dims`/`strides` from
        // `self.offset - self.start` lies inside `data`.
        Ok(unsafe {
            RawStridedMut::new_unchecked(
                data,
                self.dims(),
                self.strides(),
                self.offset - self.start as isize,
            )
        })
    }

    /// Borrows an exclusive initialised slice as a checked mutable descriptor.
    ///
    /// # Errors
    /// Returns a `StridedError` when the layout is invalid, not injective, or
    /// out of bounds for the slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::compact(&[2]).unwrap();
    /// assert!(layout.raw_mut(&mut [1]).is_err());
    /// ```
    #[inline]
    pub fn raw_mut<'a, T>(
        &'a self,
        data: &'a mut [T],
    ) -> strided_view::Result<RawStridedMut<'a, T>> {
        if self.count != 0 && self.end > data.len() {
            return Err(strided_view::StridedError::OffsetOverflow);
        }
        // INVARIANT: `Layout` validated every reachable index in
        // `self.start..self.end` at construction, and `self.end <= data.len()`
        // when non-empty.
        // SAFETY: every index reachable by `dims`/`strides` from `offset` lies
        // inside `data`.
        Ok(unsafe {
            RawStridedMut::new_unchecked(data, self.dims(), self.strides(), self.offset)
        })
    }

    /// Copies geometry from an immutable host descriptor.
    ///
    /// # Errors
    /// Returns [`LayoutError::RankMismatch`] when shape and stride ranks
    /// differ, or [`LayoutError::IndexRange`] on index overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::compact(&[2]).unwrap();
    /// assert_eq!(Layout::from_raw_ref(&layout.raw_ref(&[1, 2]).unwrap()).unwrap(), layout);
    /// ```
    pub fn from_raw_ref<T>(view: &RawStridedRef<'_, T>) -> Result<Self, LayoutError> {
        let (dims, strides, offset) = (view.dims(), view.strides(), view.offset());
        Self::new(dims, strides, offset)
    }

    /// Copies geometry from a mutable host descriptor.
    ///
    /// # Errors
    /// Returns [`LayoutError::RankMismatch`] when shape and stride ranks
    /// differ, or [`LayoutError::IndexRange`] on index overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::compact(&[2]).unwrap();
    /// assert_eq!(Layout::from_raw_mut(&layout.raw_mut(&mut [1, 2]).unwrap()).unwrap(), layout);
    /// ```
    pub fn from_raw_mut<T>(view: &RawStridedMut<'_, T>) -> Result<Self, LayoutError> {
        Self::new(view.dims(), view.strides(), view.offset())
    }
}

/// See [`Layout::offsets`].
pub(crate) struct Offsets<'a> {
    layout: &'a Layout,
    index: Slots<usize, 8>,
    offset: isize,
    left: usize,
}

impl Iterator for Offsets<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        self.left = self.left.checked_sub(1)?;
        let current = self.offset as usize;
        let axes = self.layout.dims().iter().zip(self.layout.strides());
        for (index, (&dim, &stride)) in self.index.iter_mut().zip(axes) {
            if *index + 1 < dim {
                *index += 1;
                self.offset += stride;
                break;
            }
            // Every offset stays between those of reachable elements.
            self.offset -= stride * *index as isize;
            *index = 0;
        }
        Some(current)
    }
}

/// Whether the axes walk consecutive elements in column-major order. The span
/// of a nonempty layout has been checked, so the product cannot overflow where
/// it is still compared.
fn is_contiguous(dims: &[usize], strides: &[isize]) -> bool {
    let mut step = 1_isize;
    let mut follows = |(&dim, &stride): (&usize, &isize)| {
        let follows = dim == 1 || stride == step;
        step = step.wrapping_mul(dim as isize);
        follows
    };
    dims.contains(&0) || dims.iter().zip(strides).all(&mut follows)
}

fn span(dims: &[usize], strides: &[isize], offset: isize) -> Result<Range<usize>, LayoutError> {
    if dims.len() != strides.len() {
        return Err(LayoutError::RankMismatch);
    }
    let origin = usize::try_from(offset).map_err(|_| LayoutError::IndexRange)?;
    if dims.iter().any(|&dim| dim > isize::MAX as usize) {
        return Err(LayoutError::IndexRange);
    }
    if dims.contains(&0) {
        return Ok(origin..origin);
    }
    let (mut lo, mut hi) = (offset, offset);
    for (&dim, &stride) in dims.iter().zip(strides) {
        if stride == 0 {
            continue;
        }
        let last = isize::try_from(dim - 1).map_err(|_| LayoutError::IndexRange)?;
        let delta = stride.checked_mul(last).ok_or(LayoutError::IndexRange)?;
        lo = lo
            .checked_add(delta.min(0))
            .ok_or(LayoutError::IndexRange)?;
        hi = hi
            .checked_add(delta.max(0))
            .ok_or(LayoutError::IndexRange)?;
    }
    Ok(usize::try_from(lo).map_err(|_| LayoutError::IndexRange)?..(hi as usize + 1))
}

#[cfg(test)]
mod tests;
