//! Element geometry independent of storage and dtype (T6).

use std::{ops::Range, sync::Arc};

use crate::inline::Slots;

use strided_view::{RawStridedMut, RawStridedRef};
use thiserror::Error;

/// A layout cannot describe a valid range of element indices.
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
    repr: Repr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Repr {
    Inline {
        rank: u8,
        dims: [usize; 8],
        strides: [isize; 8],
    },
    /// One shared allocation: dims followed by bit-preserving stride words.
    Spilled { rank: usize, data: Arc<[usize]> },
}

impl Repr {
    fn from_slices(dims: &[usize], strides: &[isize]) -> Self {
        let rank = dims.len();
        if rank <= 8 {
            let mut inline_dims = [0_usize; 8];
            let mut inline_strides = [0_isize; 8];
            inline_dims[..rank].copy_from_slice(dims);
            inline_strides[..rank].copy_from_slice(strides);
            return Self::Inline {
                rank: rank as u8,
                dims: inline_dims,
                strides: inline_strides,
            };
        }
        let axes: Vec<_> = dims.iter().copied().zip(strides.iter().copied()).collect();
        Self::spilled(&axes)
    }

    fn spilled(axes: &[(usize, isize)]) -> Self {
        let dims = axes.iter().map(|&(dim, _)| dim);
        let strides = axes.iter().map(|&(_, stride)| stride.cast_unsigned());
        Self::Spilled {
            rank: axes.len(),
            data: dims.chain(strides).collect(),
        }
    }

    #[inline]
    fn rank(&self) -> usize {
        match self {
            Repr::Inline { rank, .. } => *rank as usize,
            Repr::Spilled { rank, .. } => *rank,
        }
    }

    #[inline]
    fn dims(&self) -> &[usize] {
        match self {
            Repr::Inline { rank, dims, .. } => &dims[..*rank as usize],
            Repr::Spilled { rank, data } => &data[..*rank],
        }
    }

    #[inline]
    fn strides(&self) -> &[isize] {
        match self {
            Repr::Inline { rank, strides, .. } => &strides[..*rank as usize],
            Repr::Spilled { rank, data } => {
                // SAFETY (T6): the second half was filled from isize bit
                // patterns; usize and isize have identical size and alignment.
                unsafe { std::slice::from_raw_parts(data[*rank..].as_ptr().cast::<isize>(), *rank) }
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
            repr: Repr::from_slices(dims, strides),
        })
    }

    /// Constructs an offset-zero, column-major layout.
    ///
    /// # Errors
    /// Returns [`LayoutError::IndexRange`] if a dimension does not fit in
    /// `isize` or the compact stride product has an index overflow.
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
            repr: Repr::Inline {
                rank: 0,
                dims: [0; 8],
                strides: [0; 8],
            },
        }
    }

    /// Replaces the geometry by the compact layout of `rank` axes, in place.
    /// After an error the layout is unspecified but valid.
    #[inline]
    pub(crate) fn set_compact(
        &mut self,
        rank: usize,
        extent: impl Fn(usize) -> usize,
    ) -> Result<(), LayoutError> {
        *self = Self::scalar();
        let mut step = 1_isize;
        let mut empty = false;
        let mut next = |axis| -> Result<(usize, isize), LayoutError> {
            let (dim, stride) = (extent(axis), step);
            let signed = isize::try_from(dim).map_err(|_| LayoutError::IndexRange)?;
            empty |= dim == 0;
            step = step.checked_mul(signed).ok_or(LayoutError::IndexRange)?;
            Ok((dim, stride))
        };
        if let (
            Repr::Inline {
                rank: r,
                dims,
                strides,
            },
            true,
        ) = (&mut self.repr, rank <= 8)
        {
            for (axis, (dim, stride)) in dims.iter_mut().zip(strides).take(rank).enumerate() {
                (*dim, *stride) = next(axis)?;
            }
            *r = rank as u8;
        } else {
            let axes = (0..rank).map(next).collect::<Result<Vec<_>, _>>()?;
            self.repr = Repr::spilled(&axes);
        }
        self.count = step.unsigned_abs();
        self.end = self.count;
        Ok(())
    }

    /// Returns whether this is the offset-zero column-major compact layout.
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
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert!(Layout::new(&[2, 1, 3], &[1, 7, 2], 4).unwrap().is_contiguous());
    /// assert!(!Layout::new(&[2, 3], &[3, 1], 0).unwrap().is_contiguous());
    /// ```
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.contiguous
    }

    /// Returns the logical extents, one per axis.
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::compact(&[3]).unwrap().dims(), &[3]);
    /// ```
    pub fn dims(&self) -> &[usize] {
        self.repr.dims()
    }

    /// Rank and extents if they are stored inline; unused extents are zero.
    #[inline]
    pub(crate) fn inline_dims(&self) -> Option<(u8, &[usize; 8])> {
        match &self.repr {
            Repr::Inline { rank, dims, .. } => Some((*rank, dims)),
            Repr::Spilled { .. } => None,
        }
    }

    /// Returns signed strides in elements.
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::new(&[2], &[0], 0).unwrap().strides(), &[0]);
    /// ```
    pub fn strides(&self) -> &[isize] {
        self.repr.strides()
    }

    /// Returns the backing index of the logical origin.
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::new(&[2], &[-1], 1).unwrap().offset(), 1);
    /// ```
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
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let transposed = Layout::compact(&[2, 3]).unwrap().transpose(&[1, 0]).unwrap();
    /// assert_eq!(transposed.dims(), &[3, 2]);
    /// assert_eq!(transposed.strides(), &[2, 1]);
    /// ```
    pub fn transpose(&self, perm: &[usize]) -> Result<Self, LayoutError> {
        let rank = self.repr.rank();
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
            repr: Repr::from_slices(&dims, &strides),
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
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::new(&[2], &[-1], 1).unwrap();
    /// assert_eq!(layout.raw_ref(&[1, 2]).unwrap().offset(), 1);
    /// ```
    pub fn raw_ref<'a, T>(&'a self, data: &'a [T]) -> strided_view::Result<RawStridedRef<'a, T>> {
        RawStridedRef::new(data, self.dims(), self.strides(), self.offset)
    }

    /// Describes `data`, the elements of the span that starts at `start`.
    pub(crate) fn raw_span_ref<'a, T>(
        &'a self,
        data: &'a [T],
        start: usize,
    ) -> strided_view::Result<RawStridedRef<'a, T>> {
        // `span` starts at or below the offset, and both are non-negative.
        RawStridedRef::new(
            data,
            self.dims(),
            self.strides(),
            self.offset - start as isize,
        )
    }

    /// The mutable counterpart of [`Self::raw_span_ref`].
    pub(crate) fn raw_span_mut<'a, T>(
        &'a self,
        data: &'a mut [T],
        start: usize,
    ) -> strided_view::Result<RawStridedMut<'a, T>> {
        let offset = self.offset - start as isize;
        RawStridedMut::new(data, self.dims(), self.strides(), offset)
    }

    /// Borrows an exclusive initialised slice as a checked mutable descriptor.
    ///
    /// # Errors
    /// Returns a `StridedError` when the layout is invalid, not injective, or
    /// out of bounds for the slice.
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// let layout = Layout::compact(&[2]).unwrap();
    /// assert!(layout.raw_mut(&mut [1]).is_err());
    /// ```
    pub fn raw_mut<'a, T>(
        &'a self,
        data: &'a mut [T],
    ) -> strided_view::Result<RawStridedMut<'a, T>> {
        RawStridedMut::new(data, self.dims(), self.strides(), self.offset)
    }

    /// Copies geometry from an immutable host descriptor.
    ///
    /// # Errors
    /// Returns [`LayoutError::RankMismatch`] when shape and stride ranks
    /// differ, or [`LayoutError::IndexRange`] on index overflow.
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
mod tests {
    use super::*;

    #[test]
    fn offsets_walk_the_indices_in_column_major_order() {
        let offsets = |layout: &Layout| layout.offsets().collect::<Vec<_>>();
        let compact = Layout::compact(&[2, 3]).unwrap();
        assert_eq!(offsets(&compact), [0, 1, 2, 3, 4, 5]);
        assert_eq!(offsets(&compact.reversed()), [0, 2, 4, 1, 3, 5]);
        let signed = Layout::new(&[3, 1, 2], &[-2, isize::MAX, 0], 5).unwrap();
        assert_eq!(offsets(&signed), [5, 3, 1, 5, 3, 1]);
        assert_eq!(offsets(&Layout::compact(&[]).unwrap()), [0]);
        assert!(offsets(&Layout::compact(&[2, 0]).unwrap()).is_empty());
        let mut high = vec![1; 9];
        high[8] = 3;
        assert_eq!(offsets(&Layout::compact(&high).unwrap()), [0, 1, 2]);
    }
}
