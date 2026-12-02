//! Buffer-pool retention scoped to one concrete execution of a sampled plan.
//!
//! A sampled plan's sample-independent `Dense` steps can produce and free
//! temporaries far above the engine's default retention limit (n30m14: eight
//! 2^30-element results, 8 GiB each at `Complex32`). Under the default limit
//! every freed one is unmapped at once on the calling thread while the team
//! waits, and the next same-size step maps and faults in a fresh buffer
//! (#2850). For the duration of one execution the plan therefore raises the
//! engine's limit to what its own working set can reuse, and restores the
//! caller's limit on every exit, unwinding included. The engine's default is
//! unchanged.

use std::ops::{Deref, DerefMut};

use tenferro_tensor::{DType, Engine};

use super::plan::Program;

/// Freed temporaries of the largest size the scope retains: a step can free
/// both of its inputs before the next step of that size takes its output.
pub(crate) const RETAINED_LARGEST_TEMPORARIES: usize = 2;

/// The retention limit, in bytes, one execution of `program` asks for:
/// [`RETAINED_LARGEST_TEMPORARIES`] times its largest temporary, at most its
/// planned peak of live temporaries (`peak_elements`), since retaining more
/// than the program ever holds at once cannot serve a later step of it.
pub(crate) fn retention_bytes(program: &Program, peak_elements: usize, dtype: DType) -> usize {
    let largest = program
        .slot_shapes
        .iter()
        .map(|shape| shape.iter().product::<usize>())
        .max()
        .unwrap_or(0);
    largest
        .saturating_mul(RETAINED_LARGEST_TEMPORARIES)
        .min(peak_elements)
        .saturating_mul(element_bytes(dtype))
}

fn element_bytes(dtype: DType) -> usize {
    match dtype {
        DType::Bool => 1,
        DType::F32 | DType::I32 => 4,
        DType::F64 | DType::I64 | DType::C32 => 8,
        // `C64` and any external scalar: an upper bound for the cap only.
        _ => 16,
    }
}

/// An engine borrowed with its buffer retention limit raised for the scope.
///
/// The limit only ever rises: an engine without a pool, one whose limit is
/// already at least `bytes`, or one whose caller disabled retention (limit
/// zero) is left as it is. Dropping the scope restores the previous limit,
/// on a normal return, an early `?` return and an unwind alike.
pub(crate) struct RetentionScope<'a, E: Engine + ?Sized> {
    engine: &'a mut E,
    previous: Option<usize>,
}

impl<'a, E: Engine + ?Sized> RetentionScope<'a, E> {
    pub(crate) fn enter(engine: &'a mut E, bytes: usize) -> Self {
        let previous = engine
            .buffer_retention_limit_bytes()
            .filter(|&current| current != 0 && current < bytes);
        if previous.is_some() {
            engine.set_buffer_retention_limit_bytes(bytes);
        }
        Self { engine, previous }
    }
}

impl<E: Engine + ?Sized> Drop for RetentionScope<'_, E> {
    fn drop(&mut self) {
        if let Some(previous) = self.previous {
            self.engine.set_buffer_retention_limit_bytes(previous);
        }
    }
}

impl<E: Engine + ?Sized> Deref for RetentionScope<'_, E> {
    type Target = E;

    fn deref(&self) -> &E {
        self.engine
    }
}

impl<E: Engine + ?Sized> DerefMut for RetentionScope<'_, E> {
    fn deref_mut(&mut self) -> &mut E {
        self.engine
    }
}

#[cfg(test)]
mod tests;
