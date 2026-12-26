//! Admission of a contraction that writes a caller-owned destination.
//!
//! The Metal capability table serves `dot_general` on no axis, neither allocating nor
//! writing, so every destination call is refused here. The decision needs only metadata: it
//! allocates nothing, submits nothing and reads or writes no element, which is also what
//! lets the tests run it without a Metal device.

use tenferro_tensor::backend::validate_dot_general_accumulation;
use tenferro_tensor::{
    AllocationDomainId, DotGeneralAccumulation, DotGeneralConfig, Result as TensorResult,
    TensorRead, TensorWrite,
};

use super::context::check_domain;
use super::engine::MetalEngine;

const OP: &str = "dot_general_read_into_accum";

/// Refuse a destination contraction, reporting the caller's most specific mistake first.
///
/// The order is metadata, read-only storage, dtype, allocation domain, and last the missing
/// contraction itself, which holds for every destination layout and every `alpha`/`beta`.
///
/// # Errors
///
/// Always: no combination is admitted until the engine has a contraction (U5).
pub(super) fn refuse_destination(
    domain: AllocationDomainId,
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
    out: &TensorWrite<'_>,
) -> TensorResult<()> {
    validate_dot_general_accumulation(lhs, rhs, config, accumulation, out, OP)?;
    out.ensure_writable(OP)?;
    MetalEngine::kernel_dtype(lhs.dtype(), OP)?;
    for found in [
        lhs.allocation_domain(),
        rhs.allocation_domain(),
        out.as_read().allocation_domain(),
    ] {
        check_domain(domain, found, OP)?;
    }
    Err(MetalEngine::no_contraction(OP))
}

#[cfg(test)]
mod tests;
