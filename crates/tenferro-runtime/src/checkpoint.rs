use std::fmt;
use std::sync::Arc;

use tenferro_tensor::{
    shape_vec, stride_vec, tensor_layout, AllocationGroup, DType, DescriptorSlot, DynRank,
    GroupError, Tensor, TensorLayout, TensorRead, TensorValue,
};

use crate::error::{Error, ErrorPhase, Result};

/// A read-only retained tensor handle backed by one allocation group owner.
///
/// Cloning the handle retains the group container and descriptor metadata; it
/// never clones a physical allocation. Creating another physical value remains
/// an explicit tensor operation at the caller's boundary.
#[derive(Clone)]
pub struct RetainedValue {
    container: Arc<RetentionContainer>,
    dtype: DType,
    /// Logical layout this handle presents over the retained owner.
    ///
    /// A handle is its container plus one layout, so a structural view (a
    /// transpose, a compatible reshape, a slice, a stride-0 broadcast) is a new
    /// layout over the same `Arc` and copies no elements. Only a handle whose
    /// layout equals its owner's physical layout can hand the owner back
    /// ([`Self::try_into_tensor`]).
    layout: TensorLayout<DynRank>,
}

/// Why a retained handle could not hand its tensor back.
#[doc(hidden)]
#[derive(Debug)]
pub enum RetainedIntoError {
    /// Another handle still retains the same allocation.
    Shared(RetainedValue),
    /// The allocation group refused structural extraction.
    Extract {
        /// The unchanged handle.
        value: RetainedValue,
        /// The group's typed refusal.
        error: GroupError,
    },
}

/// What one retained handle holds.
// The pooled variant owns an allocation group inline; boxing it would add an
// allocation to every retained value on the hot path.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
enum RetentionContainer {
    /// Pooled storage owned through an allocation group and one descriptor slot.
    Pooled {
        group: AllocationGroup,
        slot: DescriptorSlot,
    },
    /// A caller-owned value the runtime retains without taking pool ownership.
    ///
    /// The value returns to its owner when the handle drops, and the runtime never
    /// substitutes it for pooled storage.
    CallerOwned {
        /// Boxed because a tensor value is much larger than the pooled variant.
        tensor: Box<Tensor>,
    },
    /// A whole owned tensor held without a pooled allocation group.
    ///
    /// One retained value holds exactly one tensor, so a group of one gives it
    /// nothing to pool or to share and only costs the group build
    /// (tenferro-rs#2780 item 1). The owned variant keeps the tensor whole and
    /// hands it back unchanged; a leaf's value and its semantic input share this
    /// container through `Arc` and never copy the payload (tenferro-rs#2779).
    Owned {
        /// Boxed because a tensor value is much larger than the pooled variant.
        tensor: Box<Tensor>,
    },
}

impl fmt::Debug for RetainedValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RetainedValue")
            .field("container", &self.container)
            .field("dtype", &self.dtype)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

/// Report one layout-validation failure as a runtime-state error.
fn layout_error(op: &'static str, error: tenferro_tensor::Error) -> Error {
    Error::runtime_state_source(op, ErrorPhase::Execution, error)
}

/// Report one structural-layout input failure as the tensor validation error
/// the equivalent `TensorValue` view reports, so a structural op keeps its
/// public error class.
fn layout_validation_error(op: &'static str, error: tenferro_tensor::ValidationError) -> Error {
    Error::TensorRuntime(tenferro_tensor::Error::validation(op, error))
}

impl RetainedValue {
    /// Move an owned tensor value into a retained handle.
    ///
    /// The retained container owns `value`'s physical storage and this handle
    /// keeps its layout, so a structural view is a new layout over the same
    /// `Arc` and copies no elements (tenferro-rs#2779).
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the value's descriptor cannot be
    /// transferred into a retention allocation group.
    pub fn from_tensor_value(value: TensorValue) -> Result<Self> {
        match value.try_into_group_parts() {
            Ok((group, slot, dtype, _shape)) => Ok(Self::from_group_parts(group, slot, dtype)),
            Err(value) => {
                let tensor = value.into_tensor().map_err(|_| {
                    Error::runtime_state(
                        "RetainedValue::from_tensor_value",
                        ErrorPhase::Execution,
                        "a TensorValue could not be transferred into its retention group",
                    )
                })?;
                if !matches!(tensor.dtype(), DType::External(_)) {
                    return Err(Error::runtime_state(
                        "RetainedValue::from_tensor_value",
                        ErrorPhase::Execution,
                        "a TensorValue could not be transferred into its retention group",
                    ));
                }
                // A caller-owned payload is retained directly: it owns no pooled
                // storage, so there is no group and nothing returns to a pool when
                // the handle drops.
                Ok(Self::from_owned_tensor(tensor, true))
            }
        }
    }

    /// Move an owned compact tensor into a retained handle.
    ///
    /// A compact host tensor needs no pooled group of its own: the container
    /// keeps the tensor whole and hands it back unchanged (tenferro-rs#2780
    /// item 1), and sharing that container is what makes a leaf's value and its
    /// semantic input one allocation instead of two (tenferro-rs#2779).
    pub fn from_tensor(tensor: Tensor) -> Self {
        Self::from_owned_tensor(tensor, false)
    }

    /// Retain a whole owned tensor, choosing the container by dtype.
    fn from_owned_tensor(tensor: Tensor, caller_owned: bool) -> Self {
        let dtype = tensor.dtype();
        let layout = tensor_layout(&tensor);
        let container = if caller_owned || matches!(dtype, DType::External(_)) {
            RetentionContainer::CallerOwned {
                tensor: Box::new(tensor),
            }
        } else {
            RetentionContainer::Owned {
                tensor: Box::new(tensor),
            }
        };
        Self {
            container: Arc::new(container),
            dtype,
            layout,
        }
    }

    /// Retain one descriptor of an allocation group.
    ///
    /// The handle presents the descriptor's own layout and returns the group to
    /// its pool when it drops, exactly as the pooled container requires.
    #[doc(hidden)]
    pub fn from_group_parts(group: AllocationGroup, slot: DescriptorSlot, dtype: DType) -> Self {
        // A descriptor's layout is validated when it is published, so a missing
        // one means the caller handed over a vacant slot.
        let layout = group
            .descriptor_layout(slot)
            .unwrap_or_else(|| unreachable!("a live descriptor has a layout"));
        Self {
            container: Arc::new(RetentionContainer::Pooled { group, slot }),
            dtype,
            layout,
        }
    }

    /// Present this handle's container through another layout.
    ///
    /// The result shares the same `Arc` container, so a structural view (a
    /// transpose, a compatible reshape, a slice, a stride-0 broadcast) copies no
    /// elements (tenferro-rs#2779 item 2). `layout` is validated against the
    /// container's backing storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when `layout` does not fit the retained
    /// storage.
    pub fn with_layout(&self, layout: TensorLayout<DynRank>) -> Result<Self> {
        TensorLayout::<DynRank>::from_parts(
            shape_vec(layout.shape()),
            stride_vec(layout.strides()),
            layout.offset(),
            self.backing_len()?,
        )
        .map_err(|error| layout_validation_error("RetainedValue::with_layout", error))?;
        Ok(Self {
            container: Arc::clone(&self.container),
            dtype: self.dtype,
            layout,
        })
    }

    /// Present this handle transposed, sharing the same container.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when `axes` is not a permutation of the
    /// handle's rank or the result leaves the retained storage.
    pub fn transpose(&self, axes: impl AsRef<[usize]>) -> Result<Self> {
        let layout = self
            .layout
            .transpose_view(axes)
            .map_err(|error| layout_validation_error("RetainedValue::transpose", error))?;
        self.with_layout(layout)
    }

    /// Present this handle reshaped, sharing the same container.
    ///
    /// The reshape is metadata only, so it copies no elements; a shape the
    /// retained layout cannot express is refused rather than materialized
    /// (tenferro-rs#2779 item 2).
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained layout cannot express
    /// `shape` without a copy or the element counts differ.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let layout = tenferro_tensor::reshape_layout(
            &self.layout,
            shape,
            self.backing_len()?,
            "RetainedValue::reshape",
        )
        .map_err(|error| layout_error("RetainedValue::reshape", error))?;
        self.with_layout(layout)
    }

    /// Present this handle sliced, sharing the same container.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the slice bounds are invalid or the
    /// result leaves the retained storage.
    pub fn slice(&self, config: &tenferro_tensor::SliceConfig) -> Result<Self> {
        let layout = tenferro_tensor::slice_layout(
            &self.layout,
            config,
            self.backing_len()?,
            "RetainedValue::slice",
        )
        .map_err(|error| layout_error("RetainedValue::slice", error))?;
        self.with_layout(layout)
    }

    /// Present this handle broadcast, sharing the same container.
    ///
    /// The broadcast is a stride-0 layout over the same storage, so it copies
    /// no elements (tenferro-rs#2779 item 2).
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when `dims` is not a valid mapping of the
    /// handle's axes into `shape` or an extent is incompatible.
    pub fn broadcast_in_dim(&self, shape: &[usize], dims: &[usize]) -> Result<Self> {
        let layout = self
            .layout
            .broadcast_in_dim_view::<DynRank>(shape_vec(shape), dims, self.backing_len()?)
            .map_err(|error| layout_validation_error("RetainedValue::broadcast_in_dim", error))?;
        self.with_layout(layout)
    }

    /// Number of elements in the container's backing storage.
    fn backing_len(&self) -> Result<usize> {
        let read = self.tensor_read()?;
        match read.tensor_view() {
            Some(view) => Ok(view.backing_len()),
            None => Ok(0),
        }
    }

    /// Return the layout this handle presents.
    pub fn layout(&self) -> &TensorLayout<DynRank> {
        &self.layout
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Return the strides of the presented layout, in element units.
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    /// Return the element offset of the presented layout.
    pub fn offset(&self) -> isize {
        self.layout.offset()
    }

    /// Return whether this handle presents the owner's own physical layout.
    pub fn is_owner_layout(&self) -> bool {
        match self.container.as_ref() {
            RetentionContainer::Owned { tensor } | RetentionContainer::CallerOwned { tensor } => {
                self.layout == tensor_layout(tensor)
            }
            RetentionContainer::Pooled { group, slot } => {
                group.descriptor_layout(*slot).as_ref() == Some(&self.layout)
            }
        }
    }

    /// Borrow the retained descriptor for one read-only execution boundary.
    ///
    /// An owner-layout handle borrows its owner; any other handle borrows a
    /// metadata-only view over the same storage, so no elements are copied
    /// (tenferro-rs#2779 item 2).
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained descriptor is vacant,
    /// out of bounds, or otherwise invalid in its allocation group, or when a
    /// caller-owned payload has no preset-scalar view.
    pub fn tensor_read(&self) -> Result<TensorRead<'_>> {
        match self.container.as_ref() {
            RetentionContainer::Pooled { group, slot } => TensorRead::from_group(group, *slot)
                .map_err(|error| {
                    Error::runtime_state(
                        "RetainedValue::tensor_read",
                        ErrorPhase::Execution,
                        error.to_string(),
                    )
                }),
            RetentionContainer::CallerOwned { tensor } | RetentionContainer::Owned { tensor } => {
                Ok(TensorRead::from_tensor(tensor))
            }
        }
        .and_then(|read| self.relayout(read))
    }

    /// Borrow the retained elements as one dtype-erased preset view.
    ///
    /// A caller-owned payload has no preset view; a path that needs one reports
    /// the refusal instead of borrowing the payload as bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained descriptor is invalid
    /// or the payload has no preset scalar view.
    pub fn tensor_view(&self) -> Result<tenferro_tensor::TensorView<'_>> {
        let read = self.tensor_read()?;
        match read {
            TensorRead::View(view) => Ok(view),
            // An owner-layout handle borrows its tensor as one whole read; the
            // view of that read is the preset borrow, unless the payload is
            // caller-owned and has no preset scalar.
            TensorRead::Tensor(tensor) => {
                TensorRead::from_tensor(tensor)
                    .tensor_view()
                    .ok_or_else(|| {
                        Error::runtime_state(
                            "RetainedValue::tensor_view",
                            ErrorPhase::Execution,
                            "a retained caller-owned payload has no preset scalar view",
                        )
                    })
            }
        }
    }

    /// Present `read` through this handle's layout.
    ///
    /// A handle that presents its owner's own layout borrows the owner directly;
    /// any other handle asks the tensor layer for one checked metadata-only view
    /// over the same storage.
    fn relayout<'a>(&self, read: TensorRead<'a>) -> Result<TensorRead<'a>> {
        if self.is_owner_layout() {
            return Ok(read);
        }
        read.with_layout(self.layout.clone()).map_err(|error| {
            Error::runtime_state_source("RetainedValue::relayout", ErrorPhase::Execution, error)
        })
    }

    /// Consume this handle and extract its tensor without copying.
    ///
    /// A handle shared with another clone returns [`RetainedIntoError::Shared`]
    /// unchanged, and group extraction failures return the unchanged handle with
    /// the group error. No fallback materialization is attempted.
    ///
    /// A handle that presents a metadata-only layout over its owner refuses with
    /// [`RetainedIntoError::Extract`], because the owner cannot be handed back
    /// while the layout says only part of it is visible; a caller that needs an
    /// owner materializes it explicitly at that boundary (tenferro-rs#2779).
    //
    // INVARIANT: the error variants hand the unchanged handle back, so the
    // caller can retry extraction without an implicit copy; the error is
    // deliberately as large as the handle.
    #[allow(clippy::result_large_err)]
    #[doc(hidden)]
    pub fn try_into_tensor(self) -> std::result::Result<Tensor, RetainedIntoError> {
        let owner_layout = self.is_owner_layout();
        // A strided view can never be handed back as an owner, shared or not, so
        // it is refused before uniqueness is asked; only a compact view (a slice)
        // of a uniquely held root is re-seated below.
        let compact_view = self.layout.is_compact_col_major().unwrap_or(false);
        if !owner_layout
            && (!compact_view
                || matches!(
                    self.container.as_ref(),
                    RetentionContainer::CallerOwned { .. }
                ))
        {
            // No slot index names the refusal: the handle presents a view, not
            // one descriptor of a group.
            return Err(RetainedIntoError::Extract {
                value: self,
                error: GroupError::NonCompactDescriptor { slot: 0 },
            });
        }
        let Self {
            container,
            dtype,
            layout,
        } = self;
        let container = match Arc::try_unwrap(container) {
            Ok(container) => container,
            Err(container) => {
                return Err(RetainedIntoError::Shared(Self {
                    container,
                    dtype,
                    layout,
                }))
            }
        };
        match container {
            RetentionContainer::Pooled { group, slot } => {
                Self::extract_group(group, slot, dtype, layout, owner_layout)
            }
            RetentionContainer::CallerOwned { tensor } => Ok(*tensor),
            RetentionContainer::Owned { tensor } if owner_layout => Ok(*tensor),
            RetentionContainer::Owned { tensor } => {
                // A view over a uniquely held compact owner: re-seat the owner as
                // a one-descriptor group so the slice layout can be applied
                // without copying (tenferro-rs#2023).
                match Tensor::pack_into_group(vec![*tensor]) {
                    Ok((group, slots)) => {
                        Self::extract_group(group, slots[0], dtype, layout, false)
                    }
                    Err(error) => unreachable!("an owned host tensor has a group: {error}"),
                }
            }
        }
    }

    /// Extract a uniquely held group descriptor, presenting `layout` over the
    /// retained root when it differs from the descriptor's own.
    #[allow(clippy::result_large_err)]
    fn extract_group(
        group: AllocationGroup,
        slot: DescriptorSlot,
        dtype: DType,
        layout: TensorLayout<DynRank>,
        owner_layout: bool,
    ) -> std::result::Result<Tensor, RetainedIntoError> {
        let extracted = if owner_layout {
            Tensor::from_group(group, slot)
        } else {
            // A compact slice of a uniquely held root: the owner is handed back
            // presenting the slice layout, so the whole root survives and the
            // descriptor still bounds writes (tenferro-rs#2023).
            Tensor::from_group_with_layout(group, slot, &layout)
        };
        extracted.map_err(|(group, error)| RetainedIntoError::Extract {
            value: Self {
                container: Arc::new(RetentionContainer::Pooled { group, slot }),
                dtype,
                layout,
            },
            error,
        })
    }
}

#[cfg(test)]
mod tests;
