//! Type-erased values that know their type without a call through a vtable.

use std::{
    any::{Any, TypeId},
    fmt,
    ops::{Deref, DerefMut},
    ptr,
    sync::Arc,
};

use crate::engine::Device;

/// An owning pointer `P` to a type-erased value, with the type of the value.
///
/// `dyn Any` asks the value for its type in every downcast. A warm call makes
/// four of them, and here each one is a comparison.
///
/// INVARIANT: `ty` is the type of the value behind `value`. Only the
/// constructors in this module set the two, from a value whose type is still
/// known, and nothing replaces either of them afterwards.
#[derive(Clone)]
pub(crate) struct Erased<P> {
    ty: TypeId,
    value: P,
}

impl<P> Erased<P> {
    /// `value` must point to a `T`; the constructors below make it from one.
    #[inline]
    fn pointing_to<T: 'static>(value: P) -> Self {
        let ty = TypeId::of::<T>();
        Self { ty, value }
    }
}

/// A shared immutable value of any type.
pub(crate) type Shared = Erased<Arc<dyn Any + Send + Sync>>;

impl Shared {
    pub(crate) fn shared<T: Any + Send + Sync>(value: Arc<T>) -> Self {
        Self::pointing_to::<T>(value)
    }

    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.value, &other.value)
    }

    /// Another handle of the value, if it is a `T`.
    pub(crate) fn downcast<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.value.clone().downcast().ok()
    }
}

impl Erased<Box<dyn Any + Send>> {
    /// A `Vec<T>` without elements.
    pub(crate) fn empty_vec<T: Send + 'static>() -> Self {
        Self::pointing_to::<Vec<T>>(Box::new(Vec::<T>::new()))
    }
}

impl Erased<Box<dyn Device>> {
    pub(crate) fn device<T: Device>(value: T) -> Self {
        Self::pointing_to::<T>(Box::new(value))
    }

    pub(crate) fn get_mut(&mut self) -> &mut dyn Device {
        &mut *self.value
    }
}

impl<P: Deref> Erased<P> {
    #[inline]
    pub(crate) fn is<T: 'static>(&self) -> bool {
        self.ty == TypeId::of::<T>()
    }

    #[inline]
    pub(crate) fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        let value = ptr::from_ref(&*self.value).cast::<T>();
        // SAFETY: by the invariant the value is a `T`, and it is borrowed as
        // long as `self`.
        self.is::<T>().then(|| unsafe { &*value })
    }

    #[inline]
    pub(crate) fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T>
    where
        P: DerefMut,
    {
        let is = self.is::<T>();
        let value = ptr::from_mut(&mut *self.value).cast::<T>();
        // SAFETY: as in `downcast_ref`, and `self` is borrowed exclusively.
        is.then(|| unsafe { &mut *value })
    }
}

impl<P> fmt::Debug for Erased<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Erased").field(&self.ty).finish()
    }
}

#[cfg(test)]
mod tests;
