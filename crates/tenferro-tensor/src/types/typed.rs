//! Statically typed tensor owners and views.
//!
//! Nothing below this module names the dtype-erased tensor family; conversions to
//! and from `Tensor` live under `erased`.

use crate::memory::{BackendStorage, DeviceAccessRequest, PreparedDeviceAccess};
use std::mem::size_of;
use tenferro_tensor_core::{TensorLayout, TensorRank, ValidationError};

pub(in crate::types) mod common;
pub(in crate::types) mod construct;
pub(in crate::types) mod group_owner;
pub(in crate::types) mod host;
pub(in crate::types) mod reinterpret;
pub(in crate::types) mod residency;
pub(in crate::types) mod view_mut;
pub(in crate::types) mod view_ref;

fn prepare_backend_access<'a, T: 'static, R: TensorRank>(
    buffer: &'a dyn BackendStorage<T>,
    layout: &'a TensorLayout<R>,
    op: &'static str,
) -> crate::Result<Box<dyn PreparedDeviceAccess + 'a>> {
    let domain = buffer.allocation_domain().ok_or_else(|| {
        crate::Error::runtime_state(op, "backend buffer is missing an allocation domain")
    })?;
    let allocation_id = buffer.allocation_id().ok_or_else(|| {
        crate::Error::runtime_state(op, "backend buffer is missing an allocation identity")
    })?;
    let byte_len = buffer
        .len()
        .checked_mul(size_of::<T>())
        .ok_or_else(|| crate::Error::validation(op, ValidationError::IntegerOverflow))?;
    let request = DeviceAccessRequest::new(
        domain,
        allocation_id,
        byte_len,
        size_of::<T>(),
        layout.shape(),
        layout.strides(),
        layout.offset(),
    );
    buffer
        .prepare_device_access(request)
        .map_err(|error| crate::Error::runtime_state_source(op, error))
}
