//! Entry containers that stay on the stack for the usual counts.

use std::{
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
    ptr, slice,
};

/// A vector of up to `N` inline elements. Longer contents move to the heap.
pub(crate) struct InlineVec<T, const N: usize> {
    /// Number of inline elements; zero once `spill` is in use.
    len: usize,
    inline: [MaybeUninit<T>; N],
    spill: Vec<T>,
}

impl<T, const N: usize> InlineVec<T, N> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            len: 0,
            inline: [const { MaybeUninit::uninit() }; N],
            spill: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, value: T) {
        if self.spill.is_empty() {
            if let Some(slot) = self.inline.get_mut(self.len) {
                slot.write(value);
                self.len += 1;
                return;
            }
            self.spill_inline();
        }
        self.spill.push(value);
    }

    #[cold]
    fn spill_inline(&mut self) {
        self.spill.reserve(2 * N + 1);
        let len = std::mem::take(&mut self.len);
        for slot in &self.inline[..len] {
            // SAFETY: the first `len` slots were initialised, and `len` is
            // already zero, so each value is moved out exactly once.
            self.spill.push(unsafe { slot.assume_init_read() });
        }
    }

    #[inline]
    pub(crate) fn pop(&mut self) -> Option<T> {
        if !self.spill.is_empty() {
            return self.spill.pop();
        }
        self.len = self.len.checked_sub(1)?;
        // SAFETY: this slot was initialised and is no longer counted.
        Some(unsafe { self.inline[self.len].assume_init_read() })
    }
}

impl<T, const N: usize> Drop for InlineVec<T, N> {
    #[inline]
    fn drop(&mut self) {
        let inline = ptr::slice_from_raw_parts_mut(self.inline.as_mut_ptr().cast::<T>(), self.len);
        // SAFETY: the first `len` slots are initialised and dropped only here.
        unsafe { ptr::drop_in_place(inline) };
    }
}

impl<T, const N: usize> Deref for InlineVec<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        if self.spill.is_empty() {
            // SAFETY: the first `len` slots are initialised.
            unsafe { slice::from_raw_parts(self.inline.as_ptr().cast(), self.len) }
        } else {
            &self.spill
        }
    }
}

impl<T, const N: usize> DerefMut for InlineVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        if self.spill.is_empty() {
            // SAFETY: the first `len` slots are initialised.
            unsafe { slice::from_raw_parts_mut(self.inline.as_mut_ptr().cast(), self.len) }
        } else {
            &mut self.spill
        }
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
