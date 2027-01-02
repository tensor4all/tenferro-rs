//! Explicit transfers between host memory and device domains (S4, T7).

use std::{fmt, mem::MaybeUninit};

use crate::{
    engine::Engine,
    error::Error,
    layout::Layout,
    op::{apply, Combine},
    storage::Storage,
    target::gather,
    tensor::{with_element, DType, Element, Rk, Tensor, TensorError, Ty, View},
};

/// The uninitialised host memory that a backend fills in
/// [`Device::download`](crate::engine::Device::download).
///
/// Dropping it without `finish` leaves the transfer incomplete, which is an
/// error.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::HostBytes;
/// fn len(mut bytes: HostBytes<'_>) -> usize { bytes.as_mut_slice().len() }
/// ```
#[must_use = "the transfer is incomplete until the bytes are finished"]
pub struct HostBytes<'a> {
    bytes: &'a mut [MaybeUninit<u8>],
    written: &'a mut bool,
}

impl HostBytes<'_> {
    /// The bytes of all elements, in column-major order. They are aligned for
    /// the dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::HostBytes;
    /// fn receive(bytes: &mut HostBytes<'_>, staged: &[u8]) {
    ///     bytes.as_mut_slice().write_copy_of_slice(staged);
    /// }
    /// ```
    pub fn as_mut_slice(&mut self) -> &mut [MaybeUninit<u8>] {
        self.bytes
    }

    /// Declares that every element has arrived (K2).
    ///
    /// # Safety
    /// All bytes are written, no device work still writes them, and they are
    /// valid elements of the dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::HostBytes;
    /// fn receive(mut bytes: HostBytes<'_>, staged: &[u8]) {
    ///     bytes.as_mut_slice().write_copy_of_slice(staged);
    ///     // SAFETY: every byte is a copy of a valid element's byte.
    ///     unsafe { bytes.finish() };
    /// }
    /// ```
    pub unsafe fn finish(self) {
        *self.written = true;
    }
}

impl fmt::Debug for HostBytes<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostBytes")
            .field("len", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

impl<D: Ty, R: Rk> Tensor<D, R> {
    /// Copies the elements of this view to the device of `engine`, into a
    /// compact tensor of their own. A tensor that is already there is shared
    /// and not copied.
    ///
    /// The host memory is not read after the call returns. The copy may still
    /// be queued then; the device orders it before all later work.
    ///
    /// # Errors
    /// Returns [`Error::Placement`] on a host engine, [`Error::Domain`] for
    /// device memory of another domain, [`Error::Quarantined`] for memory that
    /// must not be used, [`Error::Unsupported`] for an external payload or a
    /// device without uploads, [`TensorError::Uninitialised`], and errors of
    /// the device. A broken engine refuses with [`Error::EngineBroken`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Engine}, op::Error, tensor::{Rank, Tensor}};
    /// fn send(x: &Tensor<f64, Rank<1>>, gpu: &mut Engine) -> Result<Tensor<f64, Rank<1>>, Error> {
    ///     x.to_device(gpu)
    /// }
    /// // A host engine has no device memory.
    /// struct Host;
    /// impl Device for Host {}
    /// let refused = send(&Tensor::new([1], &[1.0])?, &mut Engine::new(Host));
    /// assert!(matches!(refused, Err(Error::Placement)));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn to_device(&self, engine: &mut Engine) -> Result<Self, Error> {
        Ok(upload(self.view(), engine)?.cast()?)
    }

    /// Copies the elements of this view from the device of `engine` to the
    /// host, into a compact tensor of their own, and waits for them. A host
    /// tensor is shared and not copied.
    ///
    /// Elements that are not contiguous are first gathered on the device.
    ///
    /// # Errors
    /// Returns [`Error::Placement`] for device memory and a host engine,
    /// [`Error::Domain`] for device memory of another domain,
    /// [`Error::Quarantined`] for memory that must not be used,
    /// [`Error::Unsupported`] for an external payload or a device that cannot
    /// gather or download the elements, [`TensorError::Uninitialised`], and
    /// errors of the device. A broken engine refuses with
    /// [`Error::EngineBroken`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Engine}, op::Error, tensor::Tensor};
    /// fn first(x: &Tensor<f64>, gpu: &mut Engine) -> Result<f64, Error> {
    ///     Ok(x.to_host(gpu)?.map()?.host()?.data()[0])
    /// }
    /// struct Host;
    /// impl Device for Host {}
    /// let x = Tensor::new([1], &[2.0])?;
    /// assert_eq!(first(&x, &mut Engine::new(Host))?, 2.0);
    /// # Ok::<(), Error>(())
    /// ```
    pub fn to_host(&self, engine: &mut Engine) -> Result<Self, Error> {
        Ok(download(self.view(), engine)?.cast()?)
    }

    /// Copies the elements of this view from the device of `source` to that of
    /// `destination`, into a compact tensor of their own. If both engines have
    /// the same domain, the tensor is shared and not copied.
    ///
    /// This is the only way across domains (S4). The copy may still be queued
    /// when the call returns. The devices order it, so this tensor may be
    /// dropped at once and the result be used at once. Elements that are not
    /// contiguous are first gathered on the source.
    ///
    /// # Errors
    /// Returns [`Error::Placement`] for host memory or a host engine,
    /// [`Error::Domain`] for memory of another domain than that of `source`,
    /// [`Error::Quarantined`] for memory that must not be used,
    /// [`Error::Unsupported`] for an external payload or devices that cannot
    /// gather the elements or copy between each other, and errors of the
    /// devices. A broken engine refuses with [`Error::EngineBroken`]. If the
    /// completion of the copy cannot be proven, both engines are broken (E5).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Engine}, op::Error, tensor::Tensor};
    /// fn hand_over(x: &Tensor, from: &mut Engine, to: &mut Engine) -> Result<Tensor, Error> {
    ///     x.to_engine(from, to)
    /// }
    /// // Host engines have no device memory.
    /// struct Host;
    /// impl Device for Host {}
    /// let x = Tensor::new([1], &[2.0])?.into_dyn();
    /// let refused = hand_over(&x, &mut Engine::new(Host), &mut Engine::new(Host));
    /// assert!(matches!(refused, Err(Error::Placement)));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn to_engine(&self, source: &mut Engine, destination: &mut Engine) -> Result<Self, Error> {
        Ok(cross(self.view(), source, destination)?.cast()?)
    }
}

fn upload(x: View<'_>, engine: &mut Engine) -> Result<Tensor, Error> {
    engine.check_usable()?;
    if engine.target().is_host() {
        return Err(Error::Placement);
    }
    if let Storage::Device(_) = x.tensor().storage() {
        engine.check_access(x.tensor())?;
        return Ok(x.to_tensor());
    }
    with_element!(x.dtype(), T => upload_elements::<T>(x, engine), _ => Err(Error::Unsupported))
}

fn upload_elements<T: Element>(x: View<'_>, engine: &mut Engine) -> Result<Tensor, Error> {
    let layout = Layout::compact(x.layout().dims()).map_err(TensorError::from)?;
    let elements = x.tensor().readable_span::<T>()?;
    if layout.element_count() == 0 {
        return empty(T::TYPE, layout, engine);
    }
    if x.layout().is_contiguous() {
        return upload_compact(elements, layout, engine);
    }
    let mut packed = blank(T::TYPE, layout.clone());
    *packed.storage_mut() = engine.allocate_host(T::TYPE, layout.element_count())?;
    // SAFETY (K2): the elements are only written here, and the tensor becomes
    // readable after `gather` has written all of them.
    gather::<T, _>(x, false, unsafe { packed.span_mut::<T>() }?.0)?;
    // SAFETY (S6): as above; the layout is compact, so there are no holes.
    unsafe { packed.set_readable() };
    engine.count_packed(layout.element_count());
    upload_compact(packed.readable_span::<T>()?, layout, engine)
}

/// Uploads the elements of a compact, nonempty `layout`.
fn upload_compact<T: Element>(
    elements: &[T],
    layout: Layout,
    engine: &mut Engine,
) -> Result<Tensor, Error> {
    let len = size_of_val(elements);
    // SAFETY: the bytes are those of the borrowed slice. An `Element` is a
    // number, a bool or a pair of floats, so it has no padding.
    let bytes = unsafe { std::slice::from_raw_parts(elements.as_ptr().cast::<u8>(), len) };
    let requested = layout.clone();
    let tensor = engine.on_device(|device| device.upload(bytes, requested, T::TYPE))?;
    arrived(tensor, T::TYPE, &layout, engine)
}

/// Checks what a backend returned for elements of `dtype` in `layout`. It obeys
/// the same rules as a fresh output.
fn arrived(
    tensor: Tensor,
    dtype: DType,
    layout: &Layout,
    engine: &Engine,
) -> Result<Tensor, Error> {
    if tensor.dtype() != dtype {
        return Err(TensorError::DType.into());
    }
    if tensor.layout() != layout {
        return Err(Error::Layout);
    }
    if !matches!(tensor.storage(), Storage::Device(_)) {
        return Err(Error::Placement);
    }
    engine.check_access(&tensor)?;
    tensor.storage().check_writable()?;
    Ok(tensor)
}

/// A device tensor without elements.
fn empty(dtype: DType, layout: Layout, engine: &mut Engine) -> Result<Tensor, Error> {
    let mut empty = blank(dtype, layout);
    *empty.storage_mut() = engine.allocate(dtype, 0, None)?;
    // SAFETY (S6): there is no element.
    unsafe { empty.set_readable() };
    Ok(empty)
}

fn cross(x: View<'_>, source: &mut Engine, destination: &mut Engine) -> Result<Tensor, Error> {
    source.check_usable()?;
    destination.check_usable()?;
    if source.target().is_host() || destination.target().is_host() {
        return Err(Error::Placement);
    }
    match x.tensor().storage() {
        Storage::Host(_) => return Err(Error::Placement),
        Storage::Device(_) => source.check_access(x.tensor())?,
        Storage::External(_) | Storage::Vacant => return Err(Error::Unsupported),
    }
    if destination.target().domain() == source.target().domain() {
        return Ok(x.to_tensor());
    }
    let layout = Layout::compact(x.layout().dims()).map_err(TensorError::from)?;
    let count = layout.element_count();
    if count == 0 {
        return empty(x.dtype(), layout, destination);
    }
    if x.layout().is_contiguous() {
        return copy_across(x, &layout, source, destination);
    }
    let gathered = apply(&Combine, source, [x])?;
    source.count_packed(count);
    // The copy is ordered before the release of the gathered elements.
    copy_across(gathered.view(), &layout, source, destination)
}

/// Copies contiguous elements into a compact tensor of `layout`.
fn copy_across(
    x: View<'_>,
    layout: &Layout,
    source: &mut Engine,
    destination: &mut Engine,
) -> Result<Tensor, Error> {
    let tensor = Engine::on_devices(source, destination, |from, to| to.copy_from(from, x))?;
    arrived(tensor, x.dtype(), layout, destination)
}

fn download(x: View<'_>, engine: &mut Engine) -> Result<Tensor, Error> {
    engine.check_usable()?;
    match x.tensor().storage() {
        Storage::Host(_) => {
            x.map()?;
            return Ok(x.to_tensor());
        }
        Storage::Device(_) => engine.check_access(x.tensor())?,
        Storage::External(_) | Storage::Vacant => return Err(Error::Unsupported),
    }
    let layout = Layout::compact(x.layout().dims()).map_err(TensorError::from)?;
    let count = layout.element_count();
    let mut y = blank(x.dtype(), layout);
    *y.storage_mut() = engine.allocate_host(x.dtype(), count)?;
    if count > 0 {
        if x.layout().is_contiguous() {
            receive(x, &mut y, engine)?;
        } else {
            let gathered = apply(&Combine, engine, [x])?;
            engine.count_packed(count);
            receive(gathered.view(), &mut y, engine)?;
        }
    }
    // SAFETY (S6): the backend declared all bytes written, or there are none.
    unsafe { y.set_readable() };
    Ok(y)
}

/// Fills the compact host tensor `y` from contiguous device elements.
fn receive(x: View<'_>, y: &mut Tensor, engine: &mut Engine) -> Result<(), Error> {
    let bytes = with_element!(y.dtype(), T => {
        // SAFETY (K2): `HostBytes` exposes the elements as uninitialised, and
        // the caller makes the tensor readable only if they were finished.
        let (elements, _) = unsafe { y.span_mut::<T>() }?;
        let len = size_of_val(elements);
        // SAFETY: the same exclusively borrowed memory; a `MaybeUninit<u8>` has
        // no alignment and no validity requirement.
        unsafe {
            std::slice::from_raw_parts_mut(elements.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
        }
    }, _ => return Err(Error::Unsupported));
    let mut written = false;
    let host = HostBytes {
        bytes,
        written: &mut written,
    };
    engine.on_device(|device| device.download(x, host))?;
    if written {
        Ok(())
    } else {
        Err(Error::Unwritten)
    }
}

/// A tensor of `layout` that has no storage yet.
fn blank(dtype: DType, layout: Layout) -> Tensor {
    let mut tensor = Tensor::vacant(dtype);
    *tensor.layout_mut() = layout;
    tensor
}
