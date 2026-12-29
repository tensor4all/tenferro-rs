//! Entry containers that stay on the stack for the usual counts.

use std::{
    mem::{ManuallyDrop, MaybeUninit},
    ops::{Deref, DerefMut},
    ptr, slice,
};

/// A vector of up to `N` inline elements. Longer contents move to the heap.
///
/// Elements are only added, so `len <= N` says that all of them are inline,
/// and the usual counts need no other test.
///
/// It has no destructor, so elements may borrow from each other's owner, but
/// they must not need one either; [`InlineVec`] takes any element.
pub(crate) struct Slots<T, const N: usize> {
    /// Number of elements. While it is at most `N`, that many slots are
    /// initialised; beyond, `spill` holds all elements.
    len: usize,
    inline: [MaybeUninit<T>; N],
    spill: Vec<T>,
}

impl<T, const N: usize> Slots<T, N> {
    #[inline]
    pub(crate) fn new() -> Self {
        const { assert!(!std::mem::needs_drop::<T>()) };
        Self::empty()
    }

    #[inline]
    fn empty() -> Self {
        Self {
            len: 0,
            inline: [const { MaybeUninit::uninit() }; N],
            spill: Vec::new(),
        }
    }

    /// Appends `value`; see [`push_with`](Self::push_with).
    #[inline(always)]
    pub(crate) fn push(&mut self, value: T) -> &mut T {
        self.push_with(|| value)
    }

    /// Appends the value of `make` and returns its place, so that a large
    /// value can be completed there instead of being moved.
    ///
    /// The value is given to no other function on the usual path, so the
    /// compiler writes its parts directly to their place. A record that is
    /// first completed elsewhere and then copied costs more than all checks of
    /// the entry together.
    #[inline(always)]
    pub(crate) fn push_with(&mut self, make: impl FnOnce() -> T) -> &mut T {
        let index = self.len;
        if index >= N {
            return self.push_spilled(make());
        }
        // The element counts only once it exists: `make` may panic.
        let place = self.inline[index].write(make());
        self.len = index + 1;
        place
    }

    #[cold]
    #[inline(never)]
    fn push_spilled(&mut self, value: T) -> &mut T {
        if self.len == N {
            self.spill.reserve(2 * N + 1);
            // SAFETY: all `N` slots are initialised. Nothing below panics
            // before `len` exceeds `N`, after which they are not used any
            // more, so each value is moved out once.
            self.spill.extend(
                self.inline
                    .iter()
                    .map(|slot| unsafe { slot.assume_init_read() }),
            );
        }
        let index = self.len;
        self.spill.push(value);
        self.len = index + 1;
        &mut self.spill[index]
    }
}

impl<T, const N: usize> Deref for Slots<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        if self.len > N {
            return &self.spill;
        }
        // SAFETY: the first `len` slots are initialised.
        unsafe { slice::from_raw_parts(self.inline.as_ptr().cast(), self.len) }
    }
}

impl<T, const N: usize> DerefMut for Slots<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        if self.len > N {
            return &mut self.spill;
        }
        // SAFETY: the first `len` slots are initialised.
        unsafe { slice::from_raw_parts_mut(self.inline.as_mut_ptr().cast(), self.len) }
    }
}

/// [`Slots`] that own their elements.
pub(crate) struct InlineVec<T, const N: usize>(ManuallyDrop<Slots<T, N>>);

impl<T, const N: usize> InlineVec<T, N> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(ManuallyDrop::new(Slots::empty()))
    }

    /// Moves all elements out.
    pub(crate) fn into_vec(self) -> Vec<T> {
        // Not dropped any more, so each element is moved out once.
        let mut this = ManuallyDrop::new(self);
        let slots = &mut *this.0;
        if slots.len > N {
            return std::mem::take(&mut slots.spill);
        }
        let inline = slots.inline[..slots.len].iter();
        // SAFETY: the first `len` slots are initialised.
        inline
            .map(|slot| unsafe { slot.assume_init_read() })
            .collect()
    }
}

impl<T, const N: usize> Drop for InlineVec<T, N> {
    #[inline]
    fn drop(&mut self) {
        #[cold]
        fn drop_spill<T>(spill: Vec<T>) {
            drop(spill);
        }
        let slots = &mut *self.0;
        if slots.len > N {
            return drop_spill(std::mem::take(&mut slots.spill));
        }
        // Without elements in it, `spill` has never allocated.
        let inline =
            ptr::slice_from_raw_parts_mut(slots.inline.as_mut_ptr().cast::<T>(), slots.len);
        // SAFETY: the first `len` slots are initialised and dropped only here.
        unsafe { ptr::drop_in_place(inline) };
    }
}

impl<T, const N: usize> Deref for InlineVec<T, N> {
    type Target = Slots<T, N>;

    #[inline]
    fn deref(&self) -> &Slots<T, N> {
        &self.0
    }
}

impl<T, const N: usize> DerefMut for InlineVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Slots<T, N> {
        &mut self.0
    }
}

#[cfg(test)]
mod tests;
