//! What outlives a submission: values to destroy later and memory whose last
//! use is not proven to be over (S3, S5, E3a).

use std::{
    any::Any,
    mem,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

/// Retirement state that an engine shares with its memory and its unfinished
/// submissions. It may outlive the engine. `B` is one device buffer.
pub(super) struct Retirement<B> {
    /// Whether `State::lost` is set, readable without the lock.
    broken: AtomicBool,
    /// How often completion was lost. Several failures before a proof are one.
    losses: AtomicU64,
    /// Stream plans that are not destroyed.
    plans: AtomicUsize,
    state: Mutex<State<B>>,
}

struct State<B> {
    /// Why the completion of earlier work is unknown: the first cause.
    lost: Option<String>,
    /// Buffers dropped since then, with their sizes.
    quarantine: Vec<(B, usize)>,
    /// Values whose last use is over.
    retired: Vec<Box<dyn Any + Send>>,
}

impl<B> Retirement<B> {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            broken: AtomicBool::new(false),
            losses: AtomicU64::new(0),
            plans: AtomicUsize::new(0),
            state: Mutex::new(State {
                lost: None,
                quarantine: Vec::new(),
                retired: Vec::new(),
            }),
        })
    }

    fn state(&self) -> MutexGuard<'_, State<B>> {
        // Every update is complete, and no destructor runs under the lock.
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Why memory of this domain must not be used now.
    pub(super) fn lost(&self) -> Option<String> {
        if !self.broken.load(Ordering::Acquire) {
            return None;
        }
        self.state().lost.clone()
    }

    /// Records that completion is unknown, and returns the first cause.
    pub(super) fn lose(&self, cause: String) -> String {
        let mut state = self.state();
        if state.lost.is_none() {
            self.losses.fetch_add(1, Ordering::Release);
        }
        self.broken.store(true, Ordering::Release);
        state.lost.get_or_insert(cause).clone()
    }

    /// A number that changes whenever completion is lost.
    pub(super) fn losses(&self) -> u64 {
        self.losses.load(Ordering::Acquire)
    }

    pub(super) fn count_plan(&self) {
        self.plans.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn uncount_plan(&self) {
        self.plans.fetch_sub(1, Ordering::Relaxed);
    }

    /// Stream plans that are cached, in use or kept by unfinished work.
    pub(super) fn plans(&self) -> usize {
        self.plans.load(Ordering::Relaxed)
    }

    /// All work is proven complete: releases the quarantine.
    pub(super) fn prove(&self) {
        let quarantine = {
            let mut state = self.state();
            state.lost = None;
            self.broken.store(false, Ordering::Release);
            mem::take(&mut state.quarantine)
        };
        drop(quarantine);
    }

    /// Releases a buffer in the order of its stream, or keeps it if unproven
    /// work may still use it.
    pub(super) fn release(&self, buffer: B, bytes: usize) {
        {
            let mut state = self.state();
            if state.lost.is_some() {
                state.quarantine.push((buffer, bytes));
                return;
            }
        }
        drop(buffer);
    }

    /// Number and bytes of the buffers in quarantine.
    pub(super) fn quarantined(&self) -> (usize, usize) {
        let state = self.state();
        let bytes = state.quarantine.iter().map(|(_, bytes)| bytes).sum();
        (state.quarantine.len(), bytes)
    }

    /// Destroys the retired values. The caller holds no lock of the runtime.
    pub(super) fn drain(&self) {
        loop {
            // A destructor may retire further values.
            let retired = mem::take(&mut self.state().retired);
            if retired.is_empty() {
                return;
            }
            drop(retired);
        }
    }
}

impl<B> Drop for Retirement<B> {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.lost.is_some() {
            // INVARIANT: nobody can prove any more that the device is done with
            // these buffers. A leak is the only safe end (S5).
            mem::forget(mem::take(&mut state.quarantine));
        }
    }
}

/// A value that a submission uses, kept by the runtime until its completion.
///
/// The runtime drops it under its own lock, where a destructor must not call
/// back into it (E3a). So this only hands the value over, and
/// [`Retirement::drain`] destroys it later.
pub(super) struct Retiring<B> {
    value: Option<Box<dyn Any + Send>>,
    retirement: Arc<Retirement<B>>,
}

impl<B> Retiring<B> {
    pub(super) fn new(value: Box<dyn Any + Send>, retirement: &Arc<Retirement<B>>) -> Self {
        Self {
            value: Some(value),
            retirement: Arc::clone(retirement),
        }
    }
}

impl<B> Drop for Retiring<B> {
    fn drop(&mut self) {
        if let Some(value) = self.value.take() {
            self.retirement.state().retired.push(value);
        }
    }
}

#[cfg(test)]
mod tests;
