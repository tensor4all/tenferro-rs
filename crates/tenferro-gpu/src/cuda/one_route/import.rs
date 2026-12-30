//! Memory of another library, borrowed read-only (S1).

use std::sync::Arc;

use cudarc::driver::sys;
use t4a_cuda_runtime as rt;
use tenferro_core::op::Error;

use super::{
    memory::{Buffer, Place, ALIGNMENT},
    retire::{Import, Imported, Uses},
    Cuda, Memory,
};
use crate::cuda::dlpack::{foreign_identity, ForeignIdentities};

/// The allocations that live imports reach into, by the base address that the
/// driver reports. Imports of one allocation share its identity and its count.
///
/// The runtime tracks when the last import of an allocation is released. After
/// that the same address starts a new identity. Dead entries are swept, so that
/// there are at most twice as many as live ones, or 64.
pub(super) type Known = ForeignIdentities<rt::ForeignBorrowRecord, Arc<Imported>>;

impl Cuda {
    /// # Safety
    /// As for [`CudaExt::import`](super::CudaExt::import).
    pub(super) unsafe fn import<O: rt::ForeignOwner + 'static>(
        &mut self,
        address: sys::CUdeviceptr,
        bytes: usize,
        ready: rt::ReadyOn,
        owner: O,
    ) -> Result<Memory, (Error, O)> {
        if let Err(error) = self.prepare() {
            return Err((error, owner));
        }
        // The core compares the alignment with the dtype.
        let alignment = alignment_of(address);
        // SAFETY: forwarded to the caller.
        let imported = unsafe {
            self.runtime
                .import_foreign(address, bytes, alignment, ready, owner)
        };
        let (buffer, allocation) = match imported {
            Ok(imported) => imported,
            Err(rt::ForeignImportRejected { error, owner }) => {
                let reason = error.to_string();
                let error = match error {
                    rt::ForeignImportError::Closed | rt::ForeignImportError::Broken { .. } => {
                        self.unproven(reason)
                    }
                    // At most a wait for the producer is enqueued, which
                    // reaches no memory.
                    _ => Error::Device(reason),
                };
                return Err((error, owner));
            }
        };
        let imported = foreign_identity(&mut self.known, &allocation, || {
            Imported::new(allocation.range_bytes(), &self.imports)
        });
        let place = Place {
            allocation: imported.id(),
            // INVARIANT: the runtime accepts only addresses at or after the
            // base, and an empty import has no base.
            offset: match bytes {
                0 => 0,
                _ => address.saturating_sub(allocation.base()) as usize,
            },
            bytes,
            alignment,
            writable: false,
        };
        let uses = Uses::of_import(&imported);
        let buffer = Buffer::Imported(buffer, Import::new(imported));
        let retirement = &self.retirement;
        Ok(Memory::at(place, buffer, self.domain, uses, retirement))
    }
}

/// The largest power of two up to [`ALIGNMENT`] that divides `address`.
fn alignment_of(address: sys::CUdeviceptr) -> usize {
    1 << address.trailing_zeros().min(ALIGNMENT.trailing_zeros())
}

#[cfg(test)]
mod tests;
