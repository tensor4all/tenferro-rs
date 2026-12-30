//! Transfers between the host and one engine, and between two engines (S4).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cudarc::driver::sys;
use t4a_cuda_runtime as rt;
use tenferro_core::{
    engine::HostBytes,
    layout::Layout,
    op::Error,
    storage::DeviceMemory,
    target::TargetMode,
    tensor::{DType, Tensor, View},
};

use super::{
    raw::{describe, Keepalive},
    staging::Lent,
    Cuda, Memory,
};

type Staging = Arc<Mutex<rt::PinnedHostBuffer>>;

fn lock(staging: &Staging) -> MutexGuard<'_, rt::PinnedHostBuffer> {
    staging.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Cuda {
    pub(super) fn send(
        &mut self,
        bytes: &[u8],
        layout: Layout,
        dtype: DType,
    ) -> Result<Tensor, Error> {
        let memory = Box::new(self.place(bytes)?);
        // SAFETY: the enqueued copy fills the memory with the elements of the
        // compact `layout`, before all later work of the stream.
        let tensor = unsafe { Tensor::from_device(layout, dtype, memory) };
        tensor.map_err(|(error, _)| error.into())
    }

    /// New memory with a copy of `bytes`, which are not read any more when this
    /// returns. Each chunk is one submission, so that a large upload fits the
    /// limits of unfinished work (S5).
    pub(super) fn place(&mut self, bytes: &[u8]) -> Result<Memory, Error> {
        let memory = self.memory(bytes.len())?;
        let mut done = 0;
        while done < bytes.len() {
            let mut chunk = self.chunk(bytes.len() - done)?;
            let capacity = chunk.len();
            let len = capacity.min(bytes.len() - done);
            let pinned = chunk.as_mut_slice();
            pinned[..len].copy_from_slice(&bytes[done..done + len]);
            let from = pinned.as_ptr();
            let keep = vec![Keepalive::new(Lent::new(chunk, &self.uploads), capacity)];
            // SAFETY: `memory` is new and holds `bytes.len()` bytes. The chunk
            // holds `len` bytes and is neither written nor freed until the copy
            // is complete.
            unsafe {
                self.submit(keep, |scope| {
                    let to = scope.write(&memory)? + done as sys::CUdeviceptr;
                    sys::cuMemcpyHtoDAsync_v2(to, from.cast(), len, scope.stream())
                        .result()
                        .map_err(|error| Error::Device(format!("cuMemcpyHtoDAsync: {error}")))
                })
            }?;
            done += len;
        }
        Ok(memory)
    }

    /// Pinned memory for the next part of an upload that has `bytes` left. It is
    /// never more than fits beside the loaded modules.
    fn chunk(&mut self, bytes: usize) -> Result<rt::PinnedHostBuffer, Error> {
        // What earlier work is done with can be used again.
        self.prepare()?;
        let config = self.runtime.config();
        let (largest, limit) = (config.max_chunk_bytes, config.pending_host_budget);
        let modules = self.runtime.stats().retirement.module_bytes;
        let most = limit.saturating_sub(modules).max(1);
        let least = bytes.min(largest).min(most);
        if let Some(chunk) = self.uploads.take(least, most) {
            return Ok(chunk);
        }
        let pinned = self.runtime.alloc_pinned(least);
        pinned.map_err(|error| self.refused(error))
    }

    /// Copies in chunks through one pinned buffer and waits for each of them.
    pub(super) fn receive(&mut self, x: View<'_>, mut y: HostBytes<'_>) -> Result<(), Error> {
        let memory = x.device::<Memory>().ok_or(Error::Placement)?;
        let size = x.dtype().size().ok_or(Error::Unsupported)?;
        let start = x.layout().span().start.checked_mul(size);
        let mut from = start.ok_or(Error::Layout)?;
        let staging = self.staging(y.as_mut_slice().len())?;
        let capacity = self.staging_len();
        for part in y.as_mut_slice().chunks_mut(capacity.max(1)) {
            let to = lock(&staging).as_mut_slice().as_mut_ptr();
            let len = part.len();
            let keep = vec![Keepalive::new(Arc::clone(&staging), capacity)];
            // SAFETY: the core checked that the elements of `x` are inside its
            // memory. The staging buffer holds `len` bytes, is kept until the
            // copy is complete, and is not looked at before.
            unsafe {
                self.submit(keep, |scope| {
                    let from = scope.read(memory)? + from as sys::CUdeviceptr;
                    sys::cuMemcpyDtoHAsync_v2(to.cast(), from, len, scope.stream())
                        .result()
                        .map_err(|error| Error::Device(format!("cuMemcpyDtoHAsync: {error}")))
                })
            }?;
            if let Err(error) = self.synchronize() {
                return Err(self.unproven(error.to_string()));
            }
            part.write_copy_of_slice(&lock(&staging).as_slice()[..len]);
            from += len;
        }
        // SAFETY: every byte is a copy of one that arrived, and the elements of
        // a readable tensor are valid.
        unsafe { y.finish() };
        Ok(())
    }

    /// Copies the contiguous elements of `x` from the memory of `source`. The
    /// runtime orders the copy on both streams, and keeps what it needs of
    /// either until the copy is complete.
    pub(super) fn fetch(&mut self, source: &mut Self, x: View<'_>) -> Result<Tensor, Error> {
        source.prepare()?;
        self.prepare()?;
        let memory = x.device::<Memory>().ok_or(Error::Placement)?;
        if !x.layout().is_contiguous() {
            return Err(Error::Layout);
        }
        let layout = Layout::compact(x.layout().dims()).map_err(|_| Error::Layout)?;
        let size = x.dtype().size().ok_or(Error::Unsupported)?;
        let bytes = layout.span().len().checked_mul(size).ok_or(Error::Layout)?;
        let part;
        let whole = if memory.byte_len() == bytes {
            memory
        } else {
            // The runtime copies whole buffers only.
            part = source.memory(bytes)?;
            let (from, to) = ((memory, x.layout()), (&part, &layout));
            // SAFETY: the elements of a tensor are initialised, and `part` is
            // new memory for exactly these elements.
            unsafe { source.update(x.dtype(), from, false, to, TargetMode::Overwrite) }?;
            &part
        };
        // The stream of `source` waits for the copy, so its proof covers it too.
        whole.read();
        let copy = |buffer: &rt::Buffer| self.runtime.copy_between(&mut source.runtime, buffer);
        // SAFETY: `whole` holds the elements of `x` and no other byte. They are
        // the initialised elements of a tensor, or the update above wrote them,
        // so the work that writes them is on the stream of `source`.
        let (buffer, route) = match unsafe { whole.with_filled(copy) }? {
            // Nobody waits for the copy, so its event is not needed.
            Ok((buffer, _, route)) => (buffer, route),
            Err(error) => return Err(self.copy_failed(source, error)),
        };
        match route {
            rt::CopyRoute::SameDevice => self.direct_copies += 1,
            rt::CopyRoute::Staged => self.staged_copies += 1,
        }
        let memory = Box::new(self.filled(buffer));
        // SAFETY: the enqueued copy fills the memory with the elements of the
        // compact `layout`, before all later work of this stream.
        let tensor = unsafe { Tensor::from_device(layout, x.dtype(), memory) };
        tensor.map_err(|(error, _)| error.into())
    }

    /// As [`refused`](Self::refused), for a call that involves two runtimes. The
    /// error does not say which one failed, so both have to prove themselves.
    fn copy_failed(&mut self, source: &mut Self, error: rt::Error) -> Error {
        match error {
            rt::Error::Async { .. } | rt::Error::Broken { .. } => {
                source.unproven(error.to_string());
                self.unproven(error.to_string())
            }
            // The copy runs here, so it is over before the source is asked.
            rt::Error::Driver { .. } => {
                let error = self.settle(describe(error));
                source.settle(error)
            }
            error => describe(error),
        }
    }

    /// Pinned memory for `bytes`, but at most one chunk of the runtime.
    fn staging(&mut self, bytes: usize) -> Result<Staging, Error> {
        let len = bytes.min(self.runtime.config().max_chunk_bytes);
        if let Some(staging) = &self.staging {
            if self.staging_len() >= len {
                return Ok(Arc::clone(staging));
            }
        }
        self.staging = None;
        let pinned = match self.runtime.alloc_pinned(len) {
            Ok(pinned) => pinned,
            Err(error) => return Err(self.refused(error)),
        };
        let staging = Arc::new(Mutex::new(pinned));
        self.staging = Some(Arc::clone(&staging));
        Ok(staging)
    }

    pub(super) fn staging_len(&self) -> usize {
        self.staging
            .as_ref()
            .map_or(0, |staging| lock(staging).len())
    }
}
