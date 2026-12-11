//! A coalescing device-memory allocator over virtual-memory management (#3030).
//!
//! The allocator core here is backend independent: everything it asks of a device goes through
//! [`VmmBackend`], which the CUDA driver implements today (`cuda::vmm`) and the HIP runtime can
//! implement later with the same calls (`hipMem*`). A fake backend drives the unit tests.
//!
//! # Layout
//!
//! - **One reserved VA range per stream** ([`VmmBackend::reserve_va`]), the size of the device's
//!   memory rounded up to the granularity. Reserving address space costs no device memory. A
//!   request that no free range of the stream can hold reserves one more range of the same size
//!   (or of the request, if larger), so address-space fragmentation never fails a request that
//!   physical memory could serve.
//! - **Physical memory mapped on demand, one chunk per granularity page**. The page size is the
//!   driver's allocation granularity ([`VmmBackend::granularity`]); the allocator chooses no size
//!   of its own. A page is mapped when a block that overlaps it is handed out and stays mapped
//!   when the block is freed.
//! - **An ordered free set with best fit**: free ranges are keyed by `(stream, size, address)`,
//!   so the smallest free range of the stream that holds a request is one ordered lookup. A
//!   range larger than the request is split; a freed range coalesces with free neighbours of the
//!   same reserved range.
//!
//! # The two measured points (#3030, A100 spike, primerose jobs 10713/10715)
//!
//! 1. **Physical chunks are created rarely and reused.** `cuMemCreate` of 8 GiB measured p50
//!    0.24 s (p99 0.42 s) and `cuMemRelease` 7.9 ms, while `cuMemMap` and `cuMemUnmap` stay at
//!    or under 0.2 ms even at 8 GiB. So a chunk that is unmapped goes to the idle list
//!    ([`Allocator::idle`]) and the next page that needs memory maps a chunk from that list before
//!    it calls [`VmmBackend::create_phys`] ([`Allocator::take_chunk`]). An ordinary free unmaps
//!    and releases nothing; [`VmmBackend::release_phys`] is called only on the out-of-memory path
//!    after its retry failed ([`Allocator::allocate`]), on an explicit
//!    [`Allocator::release_idle`] and at teardown.
//! 2. **`set_access` once per contiguous range.** `cuMemSetAccess` measured a flat ~0.84 ms from
//!    32 MiB up, so it is never called per page or per allocation: [`Allocator::map_range`] maps
//!    every missing page of a request first and then calls [`VmmBackend::set_access`] once for
//!    each contiguous run of pages it just mapped.
//!
//! # Streams
//!
//! A block belongs to the stream it was allocated on, and a free on that stream makes it
//! reusable at once: later work on the same stream is ordered after every use. A use on another
//! stream is declared with [`Allocator::record_stream`]; freeing such a block records one event
//! on each of those streams and the block becomes reusable only once they all completed
//! (torch's `record_stream`).
//!
//! # Out of memory
//!
//! When a request cannot be served — a chunk cannot be created, or a fallback allocation
//! fails — the allocator recovers once and retries ([`Allocator::recover`]): it waits for every
//! pending event, synchronizes every stream it serves, unmaps every page that lies wholly inside
//! a free range (the chunks go to the idle list, where the retry maps them where the request
//! fits), and gives wholly free fallback allocations back. Only if the retry fails too does the
//! allocator release its idle chunks to the driver and report out of memory.
//!
//! # Without VMM
//!
//! A device or driver without virtual-memory management gets the same free set over plain
//! allocations ([`VmmBackend::alloc`], `cuMemAlloc`): each allocation is its own range, split
//! and coalesced like a reserved one, and the out-of-memory path frees the wholly free ones
//! before its retry.

use std::collections::{BTreeMap, BTreeSet};

/// The stream a block belongs to, as the backend names it (a `CUstream` handle for CUDA).
pub(crate) type StreamKey = u64;

/// The alignment of every block's address and size, in bytes.
///
/// 256 bytes is the alignment `cuMemAlloc` guarantees and the alignment the cuTENSOR workspace
/// path already requests from the old pool, so a block from this allocator is aligned at least
/// as well as one from the driver. It is an alignment contract, not a size tuned to a workload:
/// physical memory is still mapped in units of the driver's granularity.
pub(crate) const BLOCK_ALIGN: u64 = 256;

/// A backend call that failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum BackendError {
    /// The device has no memory left for the call.
    #[error("{call}: out of device memory")]
    OutOfMemory {
        /// The refused call.
        call: &'static str,
    },
    /// Any other failure, with the backend's own description.
    #[error("{call} failed: {detail}")]
    Driver {
        /// The refused call.
        call: &'static str,
        /// What the backend reported.
        detail: String,
    },
}

/// Why an allocation, free or teardown failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum AllocError {
    /// The request could not be served even after the out-of-memory recovery and its retry.
    #[error(
        "out of device memory for a {requested}-byte request after one recovery and retry \
         ({stats})"
    )]
    OutOfMemory {
        /// The requested bytes, before alignment.
        requested: u64,
        /// The allocator's counters when it gave up.
        stats: Stats,
    },
    /// A request whose aligned size does not fit the address space.
    #[error("a {requested}-byte request does not fit the address space")]
    TooLarge {
        /// The requested bytes.
        requested: u64,
    },
    /// A pointer this allocator did not hand out, or already freed.
    #[error("{address:#x} is not a live allocation of this allocator")]
    UnknownPointer {
        /// The pointer that was passed in.
        address: u64,
    },
    /// A backend call failed for a reason other than memory.
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// The device calls the allocator core needs. CUDA implements them with the driver's `cuMem*`
/// virtual-memory API (`cuda::vmm`); the unit tests implement them with a fake.
///
/// Every call is made with the backend's device context current; the allocator serializes them.
pub(crate) trait VmmBackend {
    /// A physical memory chunk (`CUmemGenericAllocationHandle`).
    type Phys;
    /// A recorded stream event (`CUevent`).
    type Event;

    /// Whether the device supports virtual-memory management. Without it the allocator uses
    /// [`VmmBackend::alloc`] and [`VmmBackend::free`] only.
    fn vmm_supported(&self) -> bool;
    /// The physical allocation granularity, in bytes (`cuMemGetAllocationGranularity`).
    ///
    /// # Errors
    ///
    /// The driver's refusal.
    fn granularity(&mut self) -> Result<u64, BackendError>;
    /// The device's total memory, in bytes: the size of one reserved VA range.
    fn device_total_bytes(&self) -> u64;
    /// Reserve `bytes` of address space aligned to the granularity (`cuMemAddressReserve`).
    ///
    /// # Errors
    ///
    /// The driver's refusal; [`BackendError::OutOfMemory`] when the address space is exhausted.
    fn reserve_va(&mut self, bytes: u64) -> Result<u64, BackendError>;
    /// Give a reserved range back (`cuMemAddressFree`); nothing may be mapped in it.
    fn free_va(&mut self, va: u64, bytes: u64);
    /// Create `bytes` of physical memory (`cuMemCreate`).
    ///
    /// # Errors
    ///
    /// [`BackendError::OutOfMemory`] when the device has no memory left.
    fn create_phys(&mut self, bytes: u64) -> Result<Self::Phys, BackendError>;
    /// Give a physical chunk back to the driver (`cuMemRelease`); it must be unmapped.
    fn release_phys(&mut self, phys: Self::Phys);
    /// Map `phys` (of `bytes`) at `va` (`cuMemMap`).
    ///
    /// # Errors
    ///
    /// The driver's refusal.
    fn map(&mut self, va: u64, bytes: u64, phys: &Self::Phys) -> Result<(), BackendError>;
    /// Unmap `bytes` at `va` (`cuMemUnmap`). Nothing may still use the range.
    ///
    /// # Errors
    ///
    /// The driver's refusal.
    fn unmap(&mut self, va: u64, bytes: u64) -> Result<(), BackendError>;
    /// Make `bytes` at `va` readable and writable by the device (`cuMemSetAccess`).
    ///
    /// # Errors
    ///
    /// The driver's refusal.
    fn set_access(&mut self, va: u64, bytes: u64) -> Result<(), BackendError>;
    /// Allocate `bytes` without virtual-memory management (`cuMemAlloc`).
    ///
    /// # Errors
    ///
    /// [`BackendError::OutOfMemory`] when the device has no memory left.
    fn alloc(&mut self, bytes: u64) -> Result<u64, BackendError>;
    /// Free an allocation from [`VmmBackend::alloc`] (`cuMemFree`).
    fn free(&mut self, ptr: u64);
    /// Record an event on `stream` after the work enqueued so far (`cuEventRecord`).
    ///
    /// # Errors
    ///
    /// The driver's refusal.
    fn record_event(&mut self, stream: StreamKey) -> Result<Self::Event, BackendError>;
    /// Whether `event` completed (`cuEventQuery`).
    ///
    /// # Errors
    ///
    /// The driver's refusal, including an asynchronous failure of the work before the event.
    fn event_done(&mut self, event: &Self::Event) -> Result<bool, BackendError>;
    /// Wait until `event` completed (`cuEventSynchronize`).
    ///
    /// # Errors
    ///
    /// The driver's refusal.
    fn event_wait(&mut self, event: &Self::Event) -> Result<(), BackendError>;
    /// Destroy a completed event (`cuEventDestroy`).
    fn destroy_event(&mut self, event: Self::Event);
    /// Wait until every piece of work enqueued on `stream` completed (`cuStreamSynchronize`).
    ///
    /// # Errors
    ///
    /// The driver's refusal.
    fn synchronize(&mut self, stream: StreamKey) -> Result<(), BackendError>;
}

/// The allocator's counters, as `TENFERRO_CUDA_POOL_TRACE` prints them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    /// Address space reserved (VMM) or allocated (fallback), in bytes.
    pub(crate) reserved_bytes: u64,
    /// Device memory backing the reserved space: mapped pages (VMM) or allocations (fallback).
    pub(crate) mapped_bytes: u64,
    /// Bytes of live blocks, including freed blocks still waiting for another stream.
    pub(crate) used_bytes: u64,
    /// The largest free range, mapped or not.
    pub(crate) largest_free_bytes: u64,
    /// Physical chunks created and kept unmapped for reuse, in bytes.
    pub(crate) idle_chunk_bytes: u64,
    /// `create_phys` calls so far.
    pub(crate) phys_creates: u64,
    /// `release_phys` calls so far.
    pub(crate) phys_releases: u64,
    /// `set_access` calls so far.
    pub(crate) set_access_calls: u64,
    /// Out-of-memory recoveries so far.
    pub(crate) oom_recoveries: u64,
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "reserved_bytes {} mapped_bytes {} used_bytes {} largest_free_bytes {} \
             idle_chunk_bytes {} phys_creates {} phys_releases {} set_access_calls {} \
             oom_recoveries {}",
            self.reserved_bytes,
            self.mapped_bytes,
            self.used_bytes,
            self.largest_free_bytes,
            self.idle_chunk_bytes,
            self.phys_creates,
            self.phys_releases,
            self.set_access_calls,
            self.oom_recoveries
        )
    }
}

/// How the allocator gets device memory.
#[derive(Debug, Clone, Copy)]
enum Mode {
    /// Reserved ranges with pages of `granularity` bytes mapped on demand; a reserved range is
    /// `range_bytes` unless a request needs more.
    Vmm { granularity: u64, range_bytes: u64 },
    /// Plain allocations, one range each.
    Fallback,
}

/// One reserved VA range (VMM) or one plain allocation (fallback).
struct Segment<P> {
    base: u64,
    size: u64,
    stream: StreamKey,
    /// The chunk mapped at each page (VMM); `None` for a fallback allocation, which is backed
    /// whole for as long as it exists.
    pages: Option<Vec<Option<P>>>,
}

enum BlockState<E> {
    Free,
    /// Handed out; `uses` lists the other streams [`Allocator::record_stream`] declared.
    Used {
        uses: Vec<StreamKey>,
    },
    /// Freed, waiting for one event per declared stream.
    Pending {
        events: Vec<E>,
    },
}

struct Block<E> {
    size: u64,
    segment: usize,
    state: BlockState<E>,
}

/// Why one allocation attempt failed.
enum Attempt {
    /// Memory ran out; the out-of-memory path may recover and retry.
    OutOfMemory,
    Backend(BackendError),
}

impl From<BackendError> for Attempt {
    fn from(error: BackendError) -> Self {
        match error {
            BackendError::OutOfMemory { .. } => Attempt::OutOfMemory,
            other => Attempt::Backend(other),
        }
    }
}

/// The allocator core over one backend. See the module documentation.
pub(crate) struct Allocator<B: VmmBackend> {
    backend: B,
    mode: Mode,
    /// Indexed by a block's `segment`; a fallback allocation given back leaves `None`.
    segments: Vec<Option<Segment<B::Phys>>>,
    /// Every block, free or not, by address. Ranges never overlap, so neighbours are adjacent
    /// entries.
    blocks: BTreeMap<u64, Block<B::Event>>,
    /// Free blocks keyed `(stream, size, address)`: best fit is the first key at or above
    /// `(stream, size, 0)`.
    free: BTreeSet<(StreamKey, u64, u64)>,
    /// Addresses of blocks in [`BlockState::Pending`].
    pending: Vec<u64>,
    /// Created chunks that are not mapped anywhere, reused before a new one is created.
    idle: Vec<B::Phys>,
    stats: Stats,
}

impl<B: VmmBackend> std::fmt::Debug for Allocator<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Allocator")
            .field("mode", &self.mode)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

fn round_up(value: u64, unit: u64) -> Option<u64> {
    value.checked_add(unit - 1).map(|v| v / unit * unit)
}

impl<B: VmmBackend> Allocator<B> {
    /// An allocator over `backend`; it reserves nothing until the first request.
    ///
    /// # Errors
    ///
    /// The backend's refusal to report its granularity.
    pub(crate) fn new(mut backend: B) -> Result<Self, BackendError> {
        let mode = if backend.vmm_supported() {
            let granularity = backend.granularity()?.max(1);
            let range_bytes =
                round_up(backend.device_total_bytes().max(1), granularity).unwrap_or(granularity);
            Mode::Vmm {
                granularity,
                range_bytes,
            }
        } else {
            Mode::Fallback
        };
        Ok(Self {
            backend,
            mode,
            segments: Vec::new(),
            blocks: BTreeMap::new(),
            free: BTreeSet::new(),
            pending: Vec::new(),
            idle: Vec::new(),
            stats: Stats::default(),
        })
    }

    /// Whether the allocator maps pages through virtual-memory management.
    pub(crate) fn uses_vmm(&self) -> bool {
        matches!(self.mode, Mode::Vmm { .. })
    }

    /// The backend, for a test to inspect what was called.
    #[cfg(test)]
    pub(crate) fn backend(&self) -> &B {
        &self.backend
    }

    /// The backend, for a test to change what it will answer.
    #[cfg(test)]
    pub(crate) fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// The current counters.
    pub(crate) fn stats(&self) -> Stats {
        let largest_free_bytes = self
            .free
            .iter()
            .map(|&(_, size, _)| size)
            .max()
            .unwrap_or(0);
        let idle_chunk_bytes = match self.mode {
            Mode::Vmm { granularity, .. } => self.idle.len() as u64 * granularity,
            Mode::Fallback => 0,
        };
        Stats {
            largest_free_bytes,
            idle_chunk_bytes,
            ..self.stats
        }
    }

    /// Allocate `bytes` for work on `stream` and return the device address.
    ///
    /// The fast path is a best-fit lookup plus, for pages not mapped yet, a chunk from the idle
    /// list (or a new one) and one `set_access` per contiguous run. If memory runs out, the
    /// allocator recovers once ([`Allocator::recover`]) and retries; if the retry fails too, it
    /// releases its idle chunks to the driver and reports out of memory.
    ///
    /// # Errors
    ///
    /// [`AllocError::OutOfMemory`] after the failed retry, [`AllocError::TooLarge`] for a size
    /// that cannot be aligned, and any other backend failure.
    pub(crate) fn allocate(&mut self, stream: StreamKey, bytes: u64) -> Result<u64, AllocError> {
        let size =
            round_up(bytes.max(1), BLOCK_ALIGN).ok_or(AllocError::TooLarge { requested: bytes })?;
        self.collect_completed()?;
        match self.try_allocate(stream, size) {
            Ok(address) => return Ok(address),
            Err(Attempt::Backend(error)) => return Err(error.into()),
            Err(Attempt::OutOfMemory) => {}
        }
        self.recover()?;
        match self.try_allocate(stream, size) {
            Ok(address) => Ok(address),
            Err(Attempt::Backend(error)) => Err(error.into()),
            Err(Attempt::OutOfMemory) => {
                // The one place an ordinary run releases physical memory: the retry failed, so
                // the idle chunks go back to the driver for whoever else needs the device.
                self.release_idle();
                Err(AllocError::OutOfMemory {
                    requested: bytes,
                    stats: self.stats(),
                })
            }
        }
    }

    /// Declare that the block at `address` is also used by work on `stream`.
    ///
    /// A CUDA runtime has one stream today, so nothing in the crate declares a foreign use yet;
    /// the contract is here (and tested) for the multi-stream and tensor-storage callers of
    /// #3030's later steps.
    ///
    /// # Errors
    ///
    /// [`AllocError::UnknownPointer`] when `address` is not a live allocation.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn record_stream(
        &mut self,
        address: u64,
        stream: StreamKey,
    ) -> Result<(), AllocError> {
        let owner = self.owner_stream(address)?;
        let Some(Block {
            state: BlockState::Used { uses },
            ..
        }) = self.blocks.get_mut(&address)
        else {
            return Err(AllocError::UnknownPointer { address });
        };
        if stream != owner && !uses.contains(&stream) {
            uses.push(stream);
        }
        Ok(())
    }

    /// Whether freeing the block at `address` makes a driver call: true only for a live block
    /// that was used on another stream ([`Allocator::record_stream`]), whose free records events.
    ///
    /// A caller that cannot make the device context current (a drop on any thread) frees a block
    /// for which this is false without it: such a free only updates the free set.
    pub(crate) fn free_needs_driver(&self, address: u64) -> bool {
        matches!(
            self.blocks.get(&address),
            Some(Block {
                state: BlockState::Used { uses },
                ..
            }) if !uses.is_empty()
        )
    }

    /// Free the block at `address`.
    ///
    /// A block used only on its own stream is reusable at once. A block used on other streams
    /// records one event on each and is reusable once they all completed. Nothing is unmapped
    /// and nothing is released.
    ///
    /// # Errors
    ///
    /// [`AllocError::UnknownPointer`] when `address` is not a live allocation, and the backend's
    /// refusal to record an event.
    pub(crate) fn free(&mut self, address: u64) -> Result<(), AllocError> {
        let uses = match self.blocks.get_mut(&address) {
            Some(Block {
                state: BlockState::Used { uses },
                ..
            }) => std::mem::take(uses),
            _ => return Err(AllocError::UnknownPointer { address }),
        };
        if uses.is_empty() {
            let size = self.blocks.get(&address).map_or(0, |b| b.size);
            self.stats.used_bytes -= size;
            self.release_block(address);
            return Ok(());
        }
        let mut events = Vec::with_capacity(uses.len());
        for stream in uses {
            match self.backend.record_event(stream) {
                Ok(event) => events.push(event),
                Err(error) => {
                    // Without the event the block cannot be proven idle: it stays handed out
                    // (and is reclaimed at teardown, after every stream was synchronized).
                    for event in events {
                        let _ = self.backend.event_wait(&event);
                        self.backend.destroy_event(event);
                    }
                    return Err(error.into());
                }
            }
        }
        // A pending block still counts as used: its memory is not reusable yet.
        if let Some(block) = self.blocks.get_mut(&address) {
            block.state = BlockState::Pending { events };
        }
        self.pending.push(address);
        Ok(())
    }

    /// Give every idle chunk back to the driver (`release_phys`).
    ///
    /// Called by the out-of-memory path after its retry failed, and available to a caller whose
    /// own allocation (outside this allocator) ran out of memory.
    pub(crate) fn release_idle(&mut self) {
        for chunk in self.idle.drain(..) {
            self.backend.release_phys(chunk);
            self.stats.phys_releases += 1;
        }
    }

    /// Unmap, release and free everything, after waiting for every stream.
    ///
    /// Live blocks are released too: the caller tears down only when nothing uses them. The
    /// allocator is empty afterwards and can serve again.
    ///
    /// # Errors
    ///
    /// The first backend failure; the teardown continues past it, so as much as possible is
    /// given back.
    pub(crate) fn teardown(&mut self) -> Result<(), AllocError> {
        let mut first: Option<BackendError> = None;
        let mut note = |result: Result<(), BackendError>| {
            if let Err(error) = result {
                first.get_or_insert(error);
            }
        };
        for address in std::mem::take(&mut self.pending) {
            if let Some(Block {
                state: BlockState::Pending { events },
                ..
            }) = self.blocks.get_mut(&address)
            {
                for event in std::mem::take(events) {
                    note(self.backend.event_wait(&event));
                    self.backend.destroy_event(event);
                }
            }
        }
        let streams: BTreeSet<StreamKey> =
            self.segments.iter().flatten().map(|s| s.stream).collect();
        for stream in streams {
            note(self.backend.synchronize(stream));
        }
        for segment in std::mem::take(&mut self.segments).into_iter().flatten() {
            match (segment.pages, self.mode) {
                (Some(pages), Mode::Vmm { granularity, .. }) => {
                    for (index, page) in pages.into_iter().enumerate() {
                        if let Some(chunk) = page {
                            note(
                                self.backend
                                    .unmap(segment.base + index as u64 * granularity, granularity),
                            );
                            self.backend.release_phys(chunk);
                            self.stats.phys_releases += 1;
                        }
                    }
                    self.backend.free_va(segment.base, segment.size);
                }
                _ => self.backend.free(segment.base),
            }
        }
        self.release_idle();
        self.blocks.clear();
        self.free.clear();
        let Stats {
            phys_creates,
            phys_releases,
            set_access_calls,
            oom_recoveries,
            ..
        } = self.stats;
        self.stats = Stats {
            phys_creates,
            phys_releases,
            set_access_calls,
            oom_recoveries,
            ..Stats::default()
        };
        match first {
            Some(error) => Err(error.into()),
            None => Ok(()),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn owner_stream(&self, address: u64) -> Result<StreamKey, AllocError> {
        self.blocks
            .get(&address)
            .and_then(|block| self.segments.get(block.segment))
            .and_then(Option::as_ref)
            .map(|segment| segment.stream)
            .ok_or(AllocError::UnknownPointer { address })
    }

    /// Make every pending block whose events all completed free again.
    fn collect_completed(&mut self) -> Result<(), BackendError> {
        let mut index = 0;
        while index < self.pending.len() {
            let address = self.pending[index];
            let done = match self.blocks.get(&address) {
                Some(Block {
                    state: BlockState::Pending { events },
                    ..
                }) => {
                    let mut done = true;
                    for event in events {
                        if !self.backend.event_done(event)? {
                            done = false;
                            break;
                        }
                    }
                    done
                }
                _ => true,
            };
            if done {
                self.pending.swap_remove(index);
                self.retire_pending(address);
            } else {
                index += 1;
            }
        }
        Ok(())
    }

    /// Destroy a pending block's (completed) events and free it.
    fn retire_pending(&mut self, address: u64) {
        let Some(block) = self.blocks.get_mut(&address) else {
            return;
        };
        if let BlockState::Pending { events } =
            std::mem::replace(&mut block.state, BlockState::Used { uses: Vec::new() })
        {
            for event in events {
                self.backend.destroy_event(event);
            }
        }
        self.stats.used_bytes -= block.size;
        self.release_block(address);
    }

    /// One allocation attempt: best fit, or a new range, then map what is missing.
    fn try_allocate(&mut self, stream: StreamKey, size: u64) -> Result<u64, Attempt> {
        let address = match self.best_fit(stream, size) {
            Some(address) => address,
            None => self.grow(stream, size)?,
        };
        self.carve(address, size);
        if let Err(error) = self.map_range(address, size) {
            self.stats.used_bytes -= size;
            self.release_block(address);
            return Err(error);
        }
        Ok(address)
    }

    fn best_fit(&self, stream: StreamKey, size: u64) -> Option<u64> {
        self.free
            .range((stream, size, 0)..=(stream, u64::MAX, u64::MAX))
            .next()
            .map(|&(_, _, address)| address)
    }

    /// Add a range for `stream` that holds `size` and return its (free) base address.
    fn grow(&mut self, stream: StreamKey, size: u64) -> Result<u64, Attempt> {
        let (base, bytes, pages) = match self.mode {
            Mode::Vmm {
                granularity,
                range_bytes,
            } => {
                let bytes = round_up(size, granularity)
                    .ok_or(Attempt::OutOfMemory)?
                    .max(range_bytes);
                let base = self.backend.reserve_va(bytes)?;
                let count =
                    usize::try_from(bytes / granularity).map_err(|_| Attempt::OutOfMemory)?;
                let mut pages = Vec::with_capacity(count);
                pages.resize_with(count, || None);
                (base, bytes, Some(pages))
            }
            Mode::Fallback => {
                let base = self.backend.alloc(size)?;
                self.stats.mapped_bytes += size;
                (base, size, None)
            }
        };
        let segment = self.segments.len();
        self.segments.push(Some(Segment {
            base,
            size: bytes,
            stream,
            pages,
        }));
        self.stats.reserved_bytes += bytes;
        self.blocks.insert(
            base,
            Block {
                size: bytes,
                segment,
                state: BlockState::Free,
            },
        );
        self.free.insert((stream, bytes, base));
        Ok(base)
    }

    /// Hand out the first `size` bytes of the free block at `address`, splitting off the rest.
    fn carve(&mut self, address: u64, size: u64) {
        let Some(block) = self.blocks.get_mut(&address) else {
            return;
        };
        let (whole, segment) = (block.size, block.segment);
        let stream = self.segments[segment].as_ref().map_or(0, |s| s.stream);
        self.free.remove(&(stream, whole, address));
        block.size = size;
        block.state = BlockState::Used { uses: Vec::new() };
        self.stats.used_bytes += size;
        if whole > size {
            let rest = address + size;
            self.blocks.insert(
                rest,
                Block {
                    size: whole - size,
                    segment,
                    state: BlockState::Free,
                },
            );
            self.free.insert((stream, whole - size, rest));
        }
    }

    /// Mark the block at `address` free and coalesce it with free neighbours of its range.
    fn release_block(&mut self, address: u64) {
        let Some(block) = self.blocks.get(&address) else {
            return;
        };
        let (mut start, mut size, segment) = (address, block.size, block.segment);
        let stream = self.segments[segment].as_ref().map_or(0, |s| s.stream);
        let previous = self
            .blocks
            .range(..address)
            .next_back()
            .filter(|(&prev, b)| {
                b.segment == segment
                    && prev + b.size == address
                    && matches!(b.state, BlockState::Free)
            })
            .map(|(&prev, b)| (prev, b.size));
        if let Some((prev, prev_size)) = previous {
            self.free.remove(&(stream, prev_size, prev));
            self.blocks.remove(&address);
            start = prev;
            size += prev_size;
        }
        let end = start + size;
        let next = self
            .blocks
            .get(&end)
            .filter(|b| b.segment == segment && matches!(b.state, BlockState::Free))
            .map(|b| b.size);
        if let Some(next_size) = next {
            self.free.remove(&(stream, next_size, end));
            self.blocks.remove(&end);
            size += next_size;
        }
        if let Some(block) = self.blocks.get_mut(&start) {
            block.size = size;
            block.state = BlockState::Free;
        }
        self.free.insert((stream, size, start));
    }

    /// A chunk for one page: an idle one if there is one, a new one otherwise.
    fn take_chunk(&mut self, granularity: u64) -> Result<B::Phys, BackendError> {
        if let Some(chunk) = self.idle.pop() {
            return Ok(chunk);
        }
        let chunk = self.backend.create_phys(granularity)?;
        self.stats.phys_creates += 1;
        Ok(chunk)
    }

    /// Map every page of `[address, address + size)` that is not mapped yet, then make each
    /// contiguous run of newly mapped pages accessible with one `set_access`. On failure the
    /// pages this call mapped are unmapped again and their chunks go to the idle list.
    fn map_range(&mut self, address: u64, size: u64) -> Result<(), Attempt> {
        let Mode::Vmm { granularity, .. } = self.mode else {
            return Ok(());
        };
        let Some(segment_index) = self.blocks.get(&address).map(|b| b.segment) else {
            return Ok(());
        };
        let Some(base) = self.segments[segment_index].as_ref().map(|s| s.base) else {
            return Ok(());
        };
        let first = (address - base) / granularity;
        let last = (address - base + size).div_ceil(granularity);
        let mut mapped: Vec<u64> = Vec::new();
        let mut failure = None;
        for page in first..last {
            let is_mapped = self.segments[segment_index]
                .as_ref()
                .and_then(|s| s.pages.as_ref())
                .is_some_and(|pages| pages[page as usize].is_some());
            if is_mapped {
                continue;
            }
            let chunk = match self.take_chunk(granularity) {
                Ok(chunk) => chunk,
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            };
            let va = base + page * granularity;
            if let Err(error) = self.backend.map(va, granularity, &chunk) {
                self.idle.push(chunk);
                failure = Some(error);
                break;
            }
            if let Some(pages) = self.segments[segment_index]
                .as_mut()
                .and_then(|s| s.pages.as_mut())
            {
                pages[page as usize] = Some(chunk);
            }
            self.stats.mapped_bytes += granularity;
            mapped.push(page);
        }
        if failure.is_none() {
            // One set_access per contiguous run of the pages mapped above (#3030 point ii).
            let mut run = 0;
            while run < mapped.len() {
                let mut end = run + 1;
                while end < mapped.len() && mapped[end] == mapped[end - 1] + 1 {
                    end += 1;
                }
                let va = base + mapped[run] * granularity;
                let bytes = (end - run) as u64 * granularity;
                self.stats.set_access_calls += 1;
                if let Err(error) = self.backend.set_access(va, bytes) {
                    failure = Some(error);
                    break;
                }
                run = end;
            }
        }
        let Some(error) = failure else {
            return Ok(());
        };
        for page in mapped {
            self.unmap_page(segment_index, page, granularity);
        }
        Err(error.into())
    }

    /// Unmap one page and keep its chunk in the idle list.
    fn unmap_page(&mut self, segment_index: usize, page: u64, granularity: u64) {
        let Some(segment) = self.segments[segment_index].as_mut() else {
            return;
        };
        let base = segment.base;
        let Some(chunk) = segment.pages.as_mut().and_then(|p| p[page as usize].take()) else {
            return;
        };
        if self
            .backend
            .unmap(base + page * granularity, granularity)
            .is_err()
        {
            // The page may still be mapped: put the chunk back rather than reuse it elsewhere.
            if let Some(pages) = self.segments[segment_index]
                .as_mut()
                .and_then(|s| s.pages.as_mut())
            {
                pages[page as usize] = Some(chunk);
            }
            return;
        }
        self.stats.mapped_bytes -= granularity;
        self.idle.push(chunk);
    }

    /// The out-of-memory recovery before the one retry: wait for every pending event and every
    /// stream, then unmap each page that lies wholly in a free block (its chunk goes to the idle
    /// list) and give back wholly free fallback allocations.
    fn recover(&mut self) -> Result<(), AllocError> {
        self.stats.oom_recoveries += 1;
        for address in std::mem::take(&mut self.pending) {
            if let Some(Block {
                state: BlockState::Pending { events },
                ..
            }) = self.blocks.get(&address)
            {
                for event in events {
                    self.backend.event_wait(event)?;
                }
            }
            self.retire_pending(address);
        }
        let streams: BTreeSet<StreamKey> =
            self.segments.iter().flatten().map(|s| s.stream).collect();
        for stream in streams {
            self.backend.synchronize(stream)?;
        }
        let free: Vec<(u64, u64)> = self
            .free
            .iter()
            .map(|&(_, size, address)| (address, size))
            .collect();
        for (address, size) in free {
            let Some(segment_index) = self.blocks.get(&address).map(|b| b.segment) else {
                continue;
            };
            let Some(segment) = self.segments[segment_index].as_ref() else {
                continue;
            };
            let (base, whole, stream) = (segment.base, segment.size, segment.stream);
            match self.mode {
                Mode::Vmm { granularity, .. } => {
                    let first = (address - base).div_ceil(granularity);
                    let last = (address - base + size) / granularity;
                    for page in first..last {
                        self.unmap_page(segment_index, page, granularity);
                    }
                }
                Mode::Fallback => {
                    if address == base && size == whole {
                        self.backend.free(base);
                        self.free.remove(&(stream, size, address));
                        self.blocks.remove(&address);
                        self.segments[segment_index] = None;
                        self.stats.reserved_bytes -= whole;
                        self.stats.mapped_bytes -= whole;
                    }
                }
            }
        }
        Ok(())
    }
}

impl<B: VmmBackend> Drop for Allocator<B> {
    fn drop(&mut self) {
        // The owner tears down explicitly with its device context current; this is the
        // fallback for an allocator dropped without that (a test, an unwinding owner).
        let _ = self.teardown();
    }
}

#[cfg(test)]
mod tests;
