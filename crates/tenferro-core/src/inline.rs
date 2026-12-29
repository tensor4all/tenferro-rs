//! Entry containers that stay on the stack for the usual counts.

use std::{
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
    ptr, slice,
};

/// A vector of up to `N` inline elements. Longer contents move to the heap.
///
/// It has no destructor, so elements may borrow from each other's owner, but
/// they must not need one either; [`InlineVec`] takes any element.
pub(crate) struct Slots<T, const N: usize> {
    /// Number of elements. Up to `N` of them are inline.
    len: usize,
    inline: [MaybeUninit<T>; N],
    /// Holds all elements once there are more than `N`.
    spill: Option<Vec<T>>,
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
            spill: None,
        }
    }

    /// Appends `value` and returns its place, so that a large value can be
    /// completed there instead of being moved.
    ///
    /// `value` is given to no other function, so the compiler writes its parts
    /// directly to their place. A record that is first completed elsewhere and
    /// then copied costs more than all checks of the entry together.
    #[inline(always)]
    pub(crate) fn push(&mut self, value: T) -> &mut T {
        self.push_with(|| value)
    }

    /// [`push`](Self::push) of a value that is made where it stays.
    #[inline(always)]
    pub(crate) fn push_with(&mut self, make: impl FnOnce() -> T) -> &mut T {
        if self.len == N && self.spill.is_none() {
            self.move_to_heap();
        }
        // The element counts only once it exists: `make` may panic.
        let index = self.len;
        match &mut self.spill {
            None => {
                let place = self.inline[index].write(make());
                self.len += 1;
                place
            }
            Some(spill) => {
                spill.push(make());
                self.len += 1;
                &mut spill[index]
            }
        }
    }

    /// Moves `N` inline elements to the heap.
    #[cold]
    fn move_to_heap(&mut self) {
        let mut spill = Vec::with_capacity(2 * N + 1);
        // SAFETY: all `N` slots were initialised, and they are not used any
        // more once `spill` is set, so each value is moved out once.
        spill.extend(
            self.inline
                .iter()
                .map(|slot| unsafe { slot.assume_init_read() }),
        );
        self.spill = Some(spill);
    }

    #[inline]
    pub(crate) fn pop(&mut self) -> Option<T> {
        if let Some(spill) = &mut self.spill {
            let last = spill.pop();
            self.len = spill.len();
            return last;
        }
        self.len = self.len.checked_sub(1)?;
        // SAFETY: this slot was initialised and is no longer counted.
        Some(unsafe { self.inline[self.len].assume_init_read() })
    }
}

impl<T, const N: usize> Deref for Slots<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match &self.spill {
            // SAFETY: without a spill the first `len` slots are initialised.
            None => unsafe { slice::from_raw_parts(self.inline.as_ptr().cast(), self.len) },
            Some(spill) => spill,
        }
    }
}

impl<T, const N: usize> DerefMut for Slots<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.spill {
            // SAFETY: without a spill the first `len` slots are initialised.
            None => unsafe { slice::from_raw_parts_mut(self.inline.as_mut_ptr().cast(), self.len) },
            Some(spill) => spill,
        }
    }
}

/// [`Slots`] that own their elements.
pub(crate) struct InlineVec<T, const N: usize>(Slots<T, N>);

impl<T, const N: usize> InlineVec<T, N> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(Slots::empty())
    }
}

impl<T, const N: usize> Drop for InlineVec<T, N> {
    #[inline]
    fn drop(&mut self) {
        if self.0.spill.is_some() {
            // The `Vec` owns all elements.
            return;
        }
        let inline =
            ptr::slice_from_raw_parts_mut(self.0.inline.as_mut_ptr().cast::<T>(), self.0.len);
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
