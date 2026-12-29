//! Identity of a device allocation and the descriptors that reach into it.

use std::{
    fmt,
    hash::{Hash, Hasher},
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, Mutex, MutexGuard},
};

use super::next_id;

/// Identity of one device allocation, shared by all imports of it.
///
/// Clones are the same identity. A backend keeps one with its allocation and
/// returns a clone for every descriptor of it. The identity also knows which
/// descriptors are alive, so that storage reached by two of them is not taken
/// for exclusive (S1, K3b).
///
/// # Examples
///
/// ```
/// use tenferro_core::storage::AllocationId;
/// let id = AllocationId::new();
/// assert_eq!(id, id.clone());
/// assert_ne!(id, AllocationId::new());
/// ```
#[derive(Clone)]
pub struct AllocationId {
    id: NonZeroU64,
    /// Bytes of every live [`Extent`], in no order.
    live: Arc<Mutex<Vec<Range<usize>>>>,
}

impl AllocationId {
    /// Creates a new identity. A reused address starts with a new one.
    ///
    /// # Examples
    ///
    /// ```
    /// let _ = tenferro_core::storage::AllocationId::new();
    /// ```
    #[allow(clippy::new_without_default)] // Each call gives another identity.
    pub fn new() -> Self {
        Self {
            id: next_id(),
            live: Arc::default(),
        }
    }

    fn live(&self) -> MutexGuard<'_, Vec<Range<usize>>> {
        // No user code runs under the lock, and every update is complete.
        self.live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl PartialEq for AllocationId {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for AllocationId {}

impl Hash for AllocationId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl fmt::Debug for AllocationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("AllocationId").field(&self.id).finish()
    }
}

/// The bytes of an allocation that one accepted descriptor reaches. They count
/// as in use until this is dropped.
pub(super) struct Extent {
    allocation: AllocationId,
    bytes: Range<usize>,
}

impl Extent {
    pub(super) fn new(allocation: AllocationId, bytes: Range<usize>) -> Self {
        allocation.live().push(bytes.clone());
        Self { allocation, bytes }
    }

    /// Whether no other live descriptor reaches any of these bytes.
    pub(super) fn is_exclusive(&self) -> bool {
        let live = self.allocation.live();
        let reaching = live
            .iter()
            .filter(|other| self.bytes.start.max(other.start) < self.bytes.end.min(other.end));
        // One of them is this one, unless it is empty.
        reaching.count() <= 1
    }

    pub(super) fn space(&self) -> u64 {
        self.allocation.id.get()
    }

    pub(super) fn start(&self) -> usize {
        self.bytes.start
    }

    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }
}

impl Drop for Extent {
    fn drop(&mut self) {
        let mut live = self.allocation.live();
        if let Some(index) = live.iter().position(|bytes| *bytes == self.bytes) {
            live.swap_remove(index);
        }
    }
}
