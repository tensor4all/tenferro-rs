//! What outlives a submission: values to destroy later and memory whose last
//! use is not proven to be over (S3, S5, E3a).

use std::{
    any::Any,
    mem,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, PoisonError,
    },
};

use tenferro_core::storage::AllocationId;

/// Retirement state that an engine shares with its memory and its unfinished
/// submissions. It may outlive the engine. `B` is one device buffer.
pub(super) struct Retirement<B> {
    /// Whether `State::lost` is set, readable without the lock.
    broken: AtomicBool,
    /// How often completion was lost. Several failures before a proof are one.
    losses: AtomicU64,
    /// Stream plans that are not destroyed.
    plans: AtomicUsize,
    /// Grows whenever all work is proven complete. Only the thread that has the
    /// engine changes it.
    epoch: AtomicU64,
    state: Mutex<State<B>>,
}

/// In which epochs the work of its engine last used one allocation, or zero.
///
/// A use in the current epoch is one whose completion nobody has proven. The
/// engine may have seen parts of the work complete before; that does not count.
#[derive(Debug, Default)]
pub(super) struct Uses {
    written: AtomicU64,
    read: AtomicU64,
    /// The allocation that an import reaches into. Others may share it.
    imported: Option<Arc<Imported>>,
}

impl Uses {
    pub(super) fn of_import(allocation: &Arc<Imported>) -> Self {
        Self {
            imported: Some(Arc::clone(allocation)),
            ..Self::default()
        }
    }
}

/// Allocations and their bytes.
pub(super) type Count = (usize, usize);

/// The allocations of other libraries that an engine holds imports of. Each of
/// them counts once, however many imports reach into it.
#[derive(Debug, Default)]
pub(super) struct Imports(Mutex<Count>);

impl Imports {
    fn count(&self) -> MutexGuard<'_, Count> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn live(&self) -> Count {
        *self.count()
    }
}

/// One allocation of another library.
#[derive(Debug)]
pub(super) struct Imported {
    id: AllocationId,
    /// All of it, also what no import reaches.
    bytes: usize,
    /// Imports that are not released. It changes only under the lock of `all`.
    live: AtomicUsize,
    /// The epoch in which it was last counted in the quarantine, or zero.
    kept: AtomicU64,
    all: Arc<Imports>,
}

impl Imported {
    pub(super) fn new(bytes: usize, all: &Arc<Imports>) -> Arc<Self> {
        Arc::new(Self {
            id: AllocationId::new(),
            bytes,
            live: AtomicUsize::new(0),
            kept: AtomicU64::new(0),
            all: Arc::clone(all),
        })
    }

    pub(super) fn id(&self) -> AllocationId {
        self.id.clone()
    }
}

/// One import. It goes together with its buffer, also into the quarantine.
#[derive(Debug)]
pub(super) struct Import(Arc<Imported>);

impl Import {
    pub(super) fn new(allocation: Arc<Imported>) -> Self {
        {
            let mut all = allocation.all.count();
            // An empty import reaches into no allocation.
            if allocation.live.fetch_add(1, Ordering::Relaxed) == 0 && allocation.bytes != 0 {
                all.0 += 1;
                all.1 += allocation.bytes;
            }
        }
        Self(allocation)
    }
}

impl Drop for Import {
    fn drop(&mut self) {
        let mut all = self.0.all.count();
        if self.0.live.fetch_sub(1, Ordering::Relaxed) == 1 && self.0.bytes != 0 {
            all.0 -= 1;
            all.1 -= self.0.bytes;
        }
    }
}

struct State<B> {
    /// Why the completion of earlier work is unknown: the first cause.
    lost: Option<String>,
    /// Allocations written in this epoch that are not released. If completion is
    /// lost, they are the quarantine, together with what is only read by
    /// unproven work and dropped after that.
    unproven: Count,
    /// Buffers of the quarantine that nobody owns.
    kept: Vec<B>,
    /// Values whose last use is over.
    retired: Vec<Box<dyn Any + Send>>,
}

impl<B> Retirement<B> {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            broken: AtomicBool::new(false),
            losses: AtomicU64::new(0),
            plans: AtomicUsize::new(0),
            epoch: AtomicU64::new(1),
            state: Mutex::new(State {
                lost: None,
                unproven: (0, 0),
                kept: Vec::new(),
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

    /// Why the engine must not submit work now.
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

    /// Work that is submitted now writes an allocation of so many bytes.
    pub(super) fn wrote(&self, uses: &Uses, bytes: usize) {
        let epoch = self.epoch.load(Ordering::Relaxed);
        if bytes != 0 && uses.written.load(Ordering::Relaxed) != epoch {
            let mut state = self.state();
            uses.written.store(epoch, Ordering::Relaxed);
            state.unproven.0 += 1;
            state.unproven.1 += bytes;
        }
    }

    /// Work that is submitted now reads an allocation.
    pub(super) fn read(&self, uses: &Uses) {
        let epoch = self.epoch.load(Ordering::Relaxed);
        uses.read.store(epoch, Ordering::Relaxed);
    }

    /// Why an allocation must not be used now: work that may have written it is
    /// unproven (S5, E5). One that is only read keeps its values.
    pub(super) fn quarantine(&self, uses: &Uses) -> Option<String> {
        if !self.broken.load(Ordering::Acquire) {
            return None;
        }
        let state = self.state();
        let unproven = uses.written.load(Ordering::Relaxed) == self.epoch.load(Ordering::Relaxed);
        state.lost.clone().filter(|_| unproven)
    }

    /// All work so far is complete. This ends no quarantine; see
    /// [`prove`](Self::prove).
    pub(super) fn completed(&self) {
        let mut state = self.state();
        if state.lost.is_none() {
            self.next_epoch(&mut state);
        }
    }

    /// All work so far is complete, also that of which it was unknown: releases
    /// the quarantine.
    pub(super) fn prove(&self) {
        let kept = {
            let mut state = self.state();
            state.lost = None;
            self.broken.store(false, Ordering::Release);
            self.next_epoch(&mut state);
            mem::take(&mut state.kept)
        };
        drop(kept);
    }

    fn next_epoch(&self, state: &mut State<B>) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
        state.unproven = (0, 0);
    }

    /// Releases a buffer in the order of its stream, or keeps it if unproven
    /// work may still use it.
    pub(super) fn release(&self, buffer: B, bytes: usize, uses: &Uses) {
        {
            let mut state = self.state();
            let epoch = self.epoch.load(Ordering::Relaxed);
            let written = uses.written.load(Ordering::Relaxed) == epoch;
            let read = uses.read.load(Ordering::Relaxed) == epoch;
            if state.lost.is_none() {
                if written {
                    state.unproven.0 -= 1;
                    state.unproven.1 -= bytes;
                }
            } else if written || read {
                // Another import of the same allocation may be kept already.
                let (known, bytes) = match &uses.imported {
                    Some(shared) => {
                        let last = shared.kept.swap(epoch, Ordering::Relaxed);
                        (last == epoch, shared.bytes)
                    }
                    None => (written, bytes),
                };
                if !known {
                    state.unproven.0 += 1;
                    state.unproven.1 += bytes;
                }
                state.kept.push(buffer);
                return;
            }
        }
        drop(buffer);
    }

    /// Number and bytes of the allocations in quarantine, whether somebody owns
    /// them or not.
    pub(super) fn quarantined(&self) -> Count {
        let state = self.state();
        state.lost.as_ref().map_or((0, 0), |_| state.unproven)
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
            mem::forget(mem::take(&mut state.kept));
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
