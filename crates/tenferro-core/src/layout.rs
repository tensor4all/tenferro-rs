//! Element geometry independent of storage and dtype (T6).

use std::{ops::Range, sync::Arc};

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
    /// A transpose permutation is not a permutation of the axes.
    #[error("invalid axis permutation")]
    Permutation,
}

/// Shape, signed element strides and an offset relative to the backing slice.
///
/// ```
/// use tenferro_core::layout::Layout;
/// let reversed = Layout::new(&[3], &[-1], 2)?;
/// assert_eq!(reversed.span()?, 0..3);
/// # Ok::<(), tenferro_core::layout::LayoutError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    offset: isize,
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
        let mut uninit = Arc::new_uninit_slice(2 * rank);
        let slice = Arc::get_mut(&mut uninit).expect("fresh Arc is unique");
        for (index, &dim) in dims.iter().enumerate() {
            slice[index].write(dim);
        }
        for (index, &stride) in strides.iter().enumerate() {
            slice[rank + index].write(usize::from_ne_bytes(stride.to_ne_bytes()));
        }
        // SAFETY: every element in the 2 * rank slice was initialized above.
        let data = unsafe { uninit.assume_init() };
        Self::Spilled { rank, data }
    }

    fn rank(&self) -> usize {
        match self {
            Repr::Inline { rank, .. } => *rank as usize,
            Repr::Spilled { rank, .. } => *rank,
        }
    }

    fn dims(&self) -> &[usize] {
        match self {
            Repr::Inline { rank, dims, .. } => &dims[..*rank as usize],
            Repr::Spilled { rank, data } => &data[..*rank],
        }
    }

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
        span(dims, strides, offset)?;
        Ok(Self {
            offset,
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
        Ok(Self::compact_counted(dims)?.0)
    }

    pub(crate) fn compact_counted(dims: &[usize]) -> Result<(Self, usize), LayoutError> {
        let mut step = 1_isize;
        let mut inline_strides = [0_isize; 8];
        let mut spilled = Vec::new();
        if dims.len() > 8 {
            spilled.reserve(dims.len());
        }
        for (index, &dim) in dims.iter().enumerate() {
            if index < 8 {
                inline_strides[index] = step;
            } else {
                spilled.push(step);
            }
            let dim = isize::try_from(dim).map_err(|_| LayoutError::IndexRange)?;
            step = step.checked_mul(dim).ok_or(LayoutError::IndexRange)?;
        }
        let repr = if dims.len() <= 8 {
            let mut inline_dims = [0_usize; 8];
            inline_dims[..dims.len()].copy_from_slice(dims);
            Repr::Inline {
                rank: dims.len() as u8,
                dims: inline_dims,
                strides: inline_strides,
            }
        } else {
            let mut uninit = Arc::new_uninit_slice(2 * dims.len());
            let slice = Arc::get_mut(&mut uninit).expect("fresh Arc is unique");
            for (index, &dim) in dims.iter().enumerate() {
                slice[index].write(dim);
                let stride = if index < 8 {
                    inline_strides[index]
                } else {
                    spilled[index - 8]
                };
                slice[dims.len() + index].write(usize::from_ne_bytes(stride.to_ne_bytes()));
            }
            // SAFETY: every element in the 2 * rank slice was initialized above.
            let data = unsafe { uninit.assume_init() };
            Repr::Spilled {
                rank: dims.len(),
                data,
            }
        };
        Ok((Self { offset: 0, repr }, step as usize))
    }

    /// Returns whether this is the offset-zero column-major compact layout.
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert!(Layout::compact(&[2, 3]).unwrap().is_compact());
    /// assert!(!Layout::new(&[2], &[2], 0).unwrap().is_compact());
    /// ```
    pub fn is_compact(&self) -> bool {
        if self.offset != 0 {
            return false;
        }
        let mut step = 1_isize;
        for (&dim, &stride) in self.dims().iter().zip(self.strides()) {
            if stride != step {
                return false;
            }
            let Ok(dim) = isize::try_from(dim) else {
                return false;
            };
            let Some(next) = step.checked_mul(dim) else {
                return false;
            };
            step = next;
        }
        true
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
        if perm.len() != rank {
            return Err(LayoutError::Permutation);
        }
        let mut seen = vec![false; rank];
        for &axis in perm {
            if axis >= rank || seen[axis] {
                return Err(LayoutError::Permutation);
            }
            seen[axis] = true;
        }
        let dims = self.dims();
        let strides = self.strides();
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);
        for &axis in perm {
            new_dims.push(dims[axis]);
            new_strides.push(strides[axis]);
        }
        span(&new_dims, &new_strides, self.offset)?;
        Ok(Self {
            offset: self.offset,
            repr: Repr::from_slices(&new_dims, &new_strides),
        })
    }

    /// Returns the enclosing range of reachable element indices, including holes.
    ///
    /// # Errors
    /// Returns [`LayoutError::RankMismatch`] when shape and stride ranks
    /// differ, or [`LayoutError::IndexRange`] on index overflow.
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert_eq!(Layout::new(&[2], &[3], 1).unwrap().span().unwrap(), 1..5);
    /// ```
    pub fn span(&self) -> Result<Range<usize>, LayoutError> {
        span(self.dims(), self.strides(), self.offset)
    }

    /// Returns whether distinct logical indices reach distinct element positions.
    ///
    /// ```
    /// use tenferro_core::layout::Layout;
    /// assert!(Layout::new(&[2, 2], &[1, 2], 0).unwrap().is_injective());
    /// assert!(!Layout::new(&[2, 2], &[1, 1], 0).unwrap().is_injective());
    /// ```
    pub fn is_injective(&self) -> bool {
        if self.is_compact() || self.dims().contains(&0) {
            return true;
        }
        let Ok(count) = self.element_count() else {
            return false;
        };
        if count <= 1 {
            return true;
        }
        let dims = self.dims();
        let strides = self.strides();
        if count <= 65_536 {
            let mut seen = std::collections::HashSet::with_capacity(count);
            for linear in 0..count {
                let mut index = linear;
                let mut offset = self.offset;
                for (&dim, &stride) in dims.iter().zip(strides) {
                    let coordinate = (index % dim) as isize;
                    index /= dim;
                    let Some(delta) = coordinate.checked_mul(stride) else {
                        return false;
                    };
                    let Some(next) = offset.checked_add(delta) else {
                        return false;
                    };
                    offset = next;
                }
                if !seen.insert(offset) {
                    return false;
                }
            }
            return true;
        }
        let mut axes: Vec<(usize, usize)> = dims
            .iter()
            .zip(strides)
            .filter(|(dim, _)| **dim > 1)
            .map(|(&dim, &stride)| (dim, stride.unsigned_abs()))
            .collect();
        axes.sort_unstable_by_key(|&(_, stride)| stride);
        let mut covered = 0_u128;
        for (dim, stride) in axes {
            if stride == 0 || (covered > 0 && stride as u128 <= covered) {
                return false;
            }
            covered += (dim as u128 - 1) * stride as u128;
        }
        true
    }

    pub(crate) fn element_count(&self) -> Result<usize, LayoutError> {
        self.dims()
            .iter()
            .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or(LayoutError::IndexRange)
    }

    pub(crate) fn offset_at(&self, mut linear: usize) -> Result<isize, LayoutError> {
        let mut offset = self.offset;
        for (&dim, &stride) in self.dims().iter().zip(self.strides()) {
            if dim == 0 {
                return Err(LayoutError::IndexRange);
            }
            let coordinate = (linear % dim) as isize;
            linear /= dim;
            let delta = coordinate
                .checked_mul(stride)
                .ok_or(LayoutError::IndexRange)?;
            offset = offset.checked_add(delta).ok_or(LayoutError::IndexRange)?;
        }
        Ok(offset)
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

fn span(dims: &[usize], strides: &[isize], offset: isize) -> Result<Range<usize>, LayoutError> {
    if dims.len() != strides.len() {
        return Err(LayoutError::RankMismatch);
    }
    let origin = usize::try_from(offset).map_err(|_| LayoutError::IndexRange)?;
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
    fn offset_at_rejects_zero_extent() {
        assert!(Layout::compact(&[0]).unwrap().offset_at(0).is_err());
    }
}
