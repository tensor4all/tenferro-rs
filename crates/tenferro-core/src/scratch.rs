//! The scratch of one engine: a buffer per element type and one of raw bytes.

use std::{any::Any, mem::MaybeUninit, slice};

use crate::{engine::Usage, erased::Erased, error::Error, tensor::TensorError};

/// Alignment of byte scratch, that of a host block (S1).
pub(crate) const BYTE_ALIGN: usize = 64;

/// The unit in which byte scratch is allocated. It is never read as a value.
#[repr(C, align(64))]
struct Line([u8; BYTE_ALIGN]);

/// One buffer, a `Vec` of its element type.
///
/// The value is `Send`, because a lane may use the buffer on another thread
/// than the last one did (E4).
#[derive(Debug)]
struct Typed {
    bytes: usize,
    buffer: Erased<Box<dyn Any + Send>>,
}

/// Everything an engine keeps as scratch, with that of its lanes.
#[derive(Default)]
pub(crate) struct Scratch {
    typed: Vec<Typed>,
    bytes: Vec<MaybeUninit<Line>>,
    /// Of the lanes of the last splits, by index.
    pub(crate) lanes: Vec<Scratch>,
}

impl Scratch {
    /// Payload bytes that are kept, with those of the lanes.
    pub(crate) fn kept(&self) -> usize {
        let typed: usize = self.typed.iter().map(|typed| typed.bytes).sum();
        let lanes: usize = self.lanes.iter().map(Self::kept).sum();
        typed + size_of_val(self.bytes.as_slice()) + lanes
    }

    #[inline]
    pub(crate) fn typed<T: Copy + Send + 'static>(
        &mut self,
        usage: &mut Usage,
        len: usize,
        value: T,
    ) -> Result<&mut [T], Error> {
        let of_type = |typed: &Typed| typed.buffer.is::<Vec<T>>();
        let index = match self.typed.iter().position(of_type) {
            Some(index) => index,
            None => {
                self.typed.push(Typed {
                    bytes: 0,
                    buffer: Erased::empty_vec::<T>(),
                });
                self.typed.len() - 1
            }
        };
        let typed = &mut self.typed[index];
        match typed.buffer.downcast_mut::<Vec<T>>() {
            Some(buffer) => {
                if buffer.len() < len {
                    buffer
                        .try_reserve_exact(len - buffer.len())
                        .map_err(|_| TensorError::HostAllocation)?;
                    buffer.resize(len, value);
                    typed.bytes = len * size_of::<T>();
                }
                let scratch = &mut buffer[..len];
                usage.scratch_bytes = size_of_val(scratch).max(usage.scratch_bytes);
                Ok(scratch)
            }
            None => unreachable!("scratch is stored under its own type"),
        }
    }

    #[inline]
    pub(crate) fn bytes(
        &mut self,
        usage: &mut Usage,
        len: usize,
    ) -> Result<&mut [MaybeUninit<u8>], Error> {
        let lines = len.div_ceil(BYTE_ALIGN);
        if self.bytes.len() < lines {
            self.grow_bytes(lines)?;
        }
        usage.scratch_bytes = len.max(usage.scratch_bytes);
        let base = self.bytes.as_mut_ptr().cast::<MaybeUninit<u8>>();
        // SAFETY: the buffer holds at least `lines * BYTE_ALIGN >= len`
        // contiguous bytes of one allocation, `MaybeUninit<u8>` is valid for
        // any of them and has alignment one, and the result borrows `self`
        // exclusively, so nothing else reaches the buffer meanwhile (S6).
        Ok(unsafe { slice::from_raw_parts_mut(base, len) })
    }

    /// Borrows the whole kept byte scratch, growing it only when it holds fewer
    /// than `min_len` bytes, and keeps `usage.scratch_bytes` up to date.
    #[inline]
    pub(crate) fn bytes_at_least(
        &mut self,
        usage: &mut Usage,
        min_len: usize,
    ) -> Result<&mut [MaybeUninit<u8>], Error> {
        let lines = min_len.div_ceil(BYTE_ALIGN);
        if self.bytes.len() < lines {
            self.grow_bytes(lines)?;
        }
        let len = self.bytes.len() * BYTE_ALIGN;
        usage.scratch_bytes = len.max(usage.scratch_bytes);
        let base = self.bytes.as_mut_ptr().cast::<MaybeUninit<u8>>();
        // INVARIANT: `self.bytes` stores `MaybeUninit<Line>` where
        // `size_of::<Line>() == BYTE_ALIGN`, so `len == size_of_val(&*self.bytes)`.
        // SAFETY: the buffer holds `len` contiguous bytes of one allocation,
        // `MaybeUninit<u8>` is valid for any of them and has alignment one, and
        // the result borrows `self` exclusively, so nothing else reaches the
        // buffer meanwhile (S6).
        Ok(unsafe { slice::from_raw_parts_mut(base, len) })
    }

    /// Makes a new buffer, because the old contents mean nothing and growing in
    /// place would copy them.
    #[cold]
    fn grow_bytes(&mut self, lines: usize) -> Result<(), Error> {
        let mut grown = Vec::new();
        grown
            .try_reserve_exact(lines)
            .map_err(|_| TensorError::HostAllocation)?;
        grown.resize_with(lines, MaybeUninit::uninit);
        self.bytes = grown;
        Ok(())
    }
}
