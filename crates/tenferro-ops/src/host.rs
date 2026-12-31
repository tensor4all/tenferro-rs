//! Host-side helpers shared by the elementwise, analytic and conversion ops.

use std::mem::MaybeUninit;

use strided_kernel::{Exec, KernelStorageElement, RawStridedRef, StridedView};
use tenferro_core::{
    engine::Execution,
    op::{Error, Operand},
    target::Target,
    tensor::{Element, TensorError, View},
};
use tenferro_cpu::one_route::CpuExt;

/// Small buffer with an inline capacity of eight axes.
///
/// The hot path of every op is a rank up to eight; keeping the shape and stride
/// metadata inline keeps a warm call free of heap allocations.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum Buf<T: Copy + Default> {
    Inline { len: usize, data: [T; 8] },
    Heap(Vec<T>),
}

impl<T: Copy + Default> Buf<T> {
    pub(crate) fn filled(len: usize, value: T) -> Self {
        if len <= 8 {
            let mut data = [T::default(); 8];
            data[..len].fill(value);
            Self::Inline { len, data }
        } else {
            Self::Heap(vec![value; len])
        }
    }

    pub(crate) fn from_slice(values: &[T]) -> Self {
        if values.len() <= 8 {
            let mut data = [T::default(); 8];
            data[..values.len()].copy_from_slice(values);
            Self::Inline {
                len: values.len(),
                data,
            }
        } else {
            Self::Heap(values.to_vec())
        }
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, data } => &data[..*len],
            Self::Heap(values) => values,
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { len, data } => &mut data[..*len],
            Self::Heap(values) => values,
        }
    }
}

pub(crate) fn map_strided(error: strided_view::StridedError) -> Error {
    Error::Tensor(TensorError::View(error))
}

/// Reads a borrowed operand, refusing a donated one (these ops declare no
/// aliases).
pub(crate) fn read<'a>(operand: Operand<'a>) -> Result<(View<'a>, bool), Error> {
    match operand {
        Operand::Read { view, conj } => Ok((view, conj)),
        Operand::InTarget { .. } => Err(Error::Unsupported),
    }
}

/// A validated operand broadcast onto the output extents.
pub(crate) struct OperandSpec<'a, T: KernelStorageElement> {
    data: &'a [T],
    offset: isize,
    dims: Buf<usize>,
    strides: Buf<isize>,
}

impl<'a, T: KernelStorageElement> OperandSpec<'a, T> {
    /// Maps `view` onto `out_dims` with zero strides on broadcast axes.
    pub(crate) fn from_view(
        view: &RawStridedRef<'a, T>,
        out_dims: &[usize],
    ) -> Result<Self, Error> {
        let in_dims = view.dims();
        let in_strides = view.strides();
        if in_dims == out_dims {
            return Ok(Self {
                data: view.data(),
                offset: view.offset(),
                dims: Buf::from_slice(out_dims),
                strides: Buf::from_slice(in_strides),
            });
        }
        if in_dims.len() > out_dims.len() {
            return Err(Error::Shape);
        }
        let rank_diff = out_dims.len() - in_dims.len();
        let mut strides = Buf::filled(out_dims.len(), 0_isize);
        for (axis, slot) in strides.as_mut_slice().iter_mut().enumerate() {
            if axis < rank_diff {
                *slot = 0;
                continue;
            }
            let source_axis = axis - rank_diff;
            let source_dim = in_dims[source_axis];
            if source_dim == out_dims[axis] {
                *slot = in_strides[source_axis];
            } else if source_dim == 1 {
                *slot = 0;
            } else {
                return Err(Error::Shape);
            }
        }
        Ok(Self {
            data: view.data(),
            offset: view.offset(),
            dims: Buf::from_slice(out_dims),
            strides,
        })
    }

    pub(crate) fn strided_view(&self) -> Result<StridedView<'_, T>, Error> {
        StridedView::<T>::new(
            self.data,
            self.dims.as_slice(),
            self.strides.as_slice(),
            self.offset,
        )
        .map_err(map_strided)
    }
}

/// Converts an initialised exclusive slice into uninitialised slots.
///
/// Writing every slot overwrites the old value without reading it, which is
/// exactly what a full-overwrite destination allows.
///
/// # Safety
/// The caller must write every slot before any of the returned slots is read.
pub(crate) unsafe fn uninit_slice<T>(values: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has the same size and alignment as `T`, and every
    // initialised `T` is a valid `MaybeUninit<T>`.
    unsafe { &mut *(std::ptr::from_mut(values) as *mut [MaybeUninit<T>]) }
}

/// Writes a compact target through a closure that fills every element.
pub(crate) fn write_target<T: Element>(
    y: &mut Target<'_>,
    write: impl FnOnce(&mut [MaybeUninit<T>], &[usize], &[isize]) -> Result<(), Error>,
) -> Result<(), Error> {
    let dims = Buf::from_slice(y.layout().dims());
    let strides = Buf::from_slice(y.layout().strides());
    if y.is_fresh() {
        let mut guard = y.acquire_fresh::<T>()?;
        write(guard.as_mut_slice(), dims.as_slice(), strides.as_slice())?;
        // SAFETY (K2): `write` filled every logical element of the target.
        unsafe { guard.finish() };
    } else {
        let mut guard = y.acquire_mut::<T>()?;
        // SAFETY: `write` fills every logical slot before `guard.finish()`.
        let values = unsafe { uninit_slice(guard.as_mut_slice()) };
        write(values, dims.as_slice(), strides.as_slice())?;
        // SAFETY (K2): `write` filled every logical element of the target.
        unsafe { guard.finish() };
    }
    Ok(())
}

/// Runs a host kernel with the CPU token when the engine is a CPU engine, and
/// with the serial token for a generic host device.
pub(crate) fn with_host_exec(
    e: &mut Execution<'_>,
    kernel: impl FnOnce(Exec<'_>) -> Result<(), Error>,
) -> Result<(), Error> {
    if e.cpu().is_some() {
        return e.with_exec(|exec, _| kernel(exec));
    }
    kernel(Exec::serial())
}
