//! Statically typed tensor owners and views.
//!
//! Nothing below this module names the dtype-erased tensor family; conversions to
//! and from `Tensor` live under `erased`.

pub(in crate::types) mod common;
pub(in crate::types) mod construct;
pub(in crate::types) mod group_owner;
pub(in crate::types) mod host;
pub(in crate::types) mod residency;
