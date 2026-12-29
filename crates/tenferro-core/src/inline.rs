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
    #[inline]
    pub(crate) fn push(&mut self, value: T) -> &mut T {
        if self.spill.is_none() && self.len < N {
            self.len += 1;
            return self.inline[self.len - 1].write(value);
        }
        self.push_spilled(value)
    }

    #[cold]
    fn push_spilled(&mut self, value: T) -> &mut T {
        let inline = &self.inline;
        let spill = self.spill.get_or_insert_with(|| {
            let mut spill = Vec::with_capacity(2 * N + 1);
            // SAFETY: all `N` slots were initialised, and they are not used
            // any more once `spill` is set, so each value is moved out once.
            spill.extend(inline.iter().map(|slot| unsafe { slot.assume_init_read() }));
            spill
        });
        spill.push(value);
        self.len = spill.len();
        let last = self.len - 1;
        &mut spill[last]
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
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn values_survive_the_spill_and_drop_once() {
        let witness = Rc::new(());
        let mut values = InlineVec::<(usize, Rc<()>), 2>::new();
        for i in 0..5 {
            values.push((i, witness.clone()));
            assert_eq!(values.len(), i + 1);
        }
        values[4].0 = 9;
        assert_eq!(
            values.iter().map(|v| v.0).collect::<Vec<_>>(),
            [0, 1, 2, 3, 9]
        );
        assert_eq!(values.pop().unwrap().0, 9);
        assert_eq!(Rc::strong_count(&witness), 5);
        while values.pop().is_some() {}
        values.push((7, witness.clone()));
        assert_eq!(values[0].0, 7);
        drop(values);
        assert_eq!(Rc::strong_count(&witness), 1);
    }
}
