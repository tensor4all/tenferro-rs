//! Pinned host memory that the engine keeps between uploads.
//!
//! The runtime has a list of this kind of its own, but offers no way to empty
//! it, and a recovery has to give up what the engine pooled (E5a).

use std::{
    mem,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use t4a_cuda_runtime as rt;

/// Host memory of a fixed size.
pub(super) trait Chunk: Send + 'static {
    fn len(&self) -> usize;
}

impl Chunk for rt::PinnedHostBuffer {
    fn len(&self) -> usize {
        self.len()
    }
}

/// Chunks that no work uses.
pub(super) struct Idle<B> {
    /// The most bytes that are kept.
    limit: usize,
    chunks: Mutex<Vec<B>>,
}

impl<B: Chunk> Idle<B> {
    pub(super) fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            chunks: Mutex::new(Vec::new()),
        })
    }

    fn chunks(&self) -> MutexGuard<'_, Vec<B>> {
        // No chunk is destroyed under the lock, and nothing else can panic.
        self.chunks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The smallest chunk with at least `least` and at most `most` bytes. All of
    /// it counts as pending while it is in use.
    pub(super) fn take(&self, least: usize, most: usize) -> Option<B> {
        let mut chunks = self.chunks();
        let sizes = chunks.iter().map(Chunk::len).enumerate();
        let fits = sizes.filter(|(_, len)| (least..=most).contains(len));
        let (index, _) = fits.min_by_key(|(_, len)| *len)?;
        Some(chunks.swap_remove(index))
    }

    fn give(&self, chunk: B) {
        let mut chunks = self.chunks();
        let kept: usize = chunks.iter().map(Chunk::len).sum();
        if kept + chunk.len() <= self.limit {
            chunks.push(chunk);
            return;
        }
        drop(chunks);
        drop(chunk);
    }

    pub(super) fn bytes(&self) -> usize {
        self.chunks().iter().map(Chunk::len).sum()
    }

    /// Frees all chunks.
    pub(super) fn clear(&self) {
        let chunks = mem::take(&mut *self.chunks());
        drop(chunks);
    }
}

/// A chunk that a submission reads. It is idle again once this is dropped,
/// which the engine does after the work is complete (E3a).
pub(super) struct Lent<B: Chunk> {
    chunk: Option<B>,
    idle: Arc<Idle<B>>,
}

impl<B: Chunk> Lent<B> {
    pub(super) fn new(chunk: B, idle: &Arc<Idle<B>>) -> Self {
        Self {
            chunk: Some(chunk),
            idle: Arc::clone(idle),
        }
    }
}

impl<B: Chunk> Drop for Lent<B> {
    fn drop(&mut self) {
        if let Some(chunk) = self.chunk.take() {
            self.idle.give(chunk);
        }
    }
}

#[cfg(test)]
mod tests;
