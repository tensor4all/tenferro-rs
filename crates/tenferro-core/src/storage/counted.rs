//! Shared ownership that can prove it is exclusive (S2).

use std::{
    any::Any,
    ops::Deref,
    sync::{
        atomic::{fence, Ordering},
        Arc,
    },
};

/// An [`Arc`] that never has a `Weak`, so its strong count alone tells whether
/// a handle is the only one.
///
/// [`is_exclusive`](Self::is_exclusive) takes the place of [`Arc::get_mut`],
/// which decides the same but locks the weak count with an atomic exchange.
/// The proof has two parts.
///
/// **Nobody else can reach the value.** A handle comes from [`new`](Self::new),
/// from [`erased`](Self::erased), from `clone` or, with the count that
/// `into_raw` left behind, from `from_raw`. The inner `Arc` is private to this
/// module, which never downgrades or lends it. Every reference to the value is
/// therefore borrowed from a handle that is counted. If a holder of `&mut` to
/// one handle reads a count of one, that handle is the only one, and as only a
/// handle can be cloned, none appears while the borrow lasts. The one cannot be
/// out of date: the increment that made this handle, and every clone taken from
/// it, happened before the borrow, so the load returns their value or a later
/// one. After them the count is one only once all other handles are gone.
///
/// **All earlier uses are finished.** `Arc` decrements the count with release
/// ordering when a handle is dropped, and `clone` only increments it, so each
/// decrement heads a release sequence that all later changes of the count
/// belong to. A load that returns one has read from the release sequence of
/// every decrement before it. The acquire fence after that load therefore
/// synchronises with each dropped handle: whatever another thread did through
/// its handle happens before whatever follows here. The load itself may be
/// relaxed. If it returns an older, larger count, the answer is only "shared".
///
/// The release decrement is how the standard library implements `Arc`, and
/// `Arc::get_mut` relies on the same one; it is not a documented promise. The
/// tests that race a drop against this check run under Miri with that library
/// and report a data race when the fence is missing.
pub(super) struct Counted<T: ?Sized>(Arc<T>);

impl<T> Counted<T> {
    pub(super) fn new(value: T) -> Self {
        Self(Arc::new(value))
    }

    /// Gives the handle up without changing the count.
    #[inline]
    pub(super) fn into_raw(this: Self) -> *const T {
        Arc::into_raw(this.0)
    }

    /// Takes back the handle that [`into_raw`](Self::into_raw) gave up.
    ///
    /// # Safety
    /// `raw` came from `into_raw` and is taken back once.
    #[inline]
    pub(super) unsafe fn from_raw(raw: *const T) -> Self {
        // SAFETY: the caller hands over the count that `into_raw` left behind.
        Self(unsafe { Arc::from_raw(raw) })
    }
}

impl Counted<dyn Any + Send + Sync> {
    pub(super) fn erased<T: Any + Send + Sync>(value: T) -> Self {
        Self(Arc::new(value))
    }
}

impl<T: ?Sized> Counted<T> {
    /// Whether this is the only handle, which then stays the only one for as
    /// long as it is borrowed. This is the proof that a write needs.
    #[inline]
    pub(super) fn is_exclusive(&mut self) -> bool {
        self.appears_exclusive()
    }

    /// [`is_exclusive`](Self::is_exclusive) through a shared borrow. Another
    /// holder of the same borrow could clone the handle afterwards, so the
    /// answer is a proof only for a caller that owns the handle or has it
    /// borrowed exclusively further up. All earlier uses are finished as well.
    #[inline]
    pub(super) fn appears_exclusive(&self) -> bool {
        if Arc::strong_count(&self.0) != 1 {
            return false;
        }
        fence(Ordering::Acquire);
        true
    }
}

// Not derived: a derive would ask for `T: Clone`.
impl<T: ?Sized> Clone for Counted<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: ?Sized> Deref for Counted<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

#[cfg(test)]
mod tests;
