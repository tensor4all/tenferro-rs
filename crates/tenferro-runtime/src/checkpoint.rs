use std::fmt;
use std::sync::{Arc, OnceLock};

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
    /// Logical layout this handle presents when it differs from the owner's
    /// physical layout.
    ///
    /// `None` means this handle presents the owner's own layout directly, so
    /// `is_owner_layout`, `shape`, `tensor_read`, and `try_into_tensor` avoid
    /// rebuilding or comparing layouts on every call (#2635). A structural view
    /// (a transpose, a compatible reshape, a slice, a stride-0 broadcast) holds
    /// `Some(layout)` over the same `Arc` container and copies no elements
    /// (tenferro-rs#2779 item 2).
    view_layout: Option<Arc<TensorLayout<DynRank>>>,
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

/// Storage plus lazily cached physical layout shared behind one `Arc`.
struct RetentionContainer {
    kind: RetentionContainerKind,
    owner_layout: OnceLock<Box<TensorLayout<DynRank>>>,
}

impl RetentionContainer {
    fn new(kind: RetentionContainerKind) -> Self {
        Self {
            kind,
            owner_layout: OnceLock::new(),
        }
    }

    fn owner_layout(&self) -> &TensorLayout<DynRank> {
        self.owner_layout
            .get_or_init(|| Box::new(self.kind.compute_owner_layout()))
    }
}

/// What one retained handle holds.
// The pooled variant owns an allocation group inline; boxing it would add an
// allocation to every retained value on the hot path. `Tensor` is smaller than
// `AllocationGroup`, so storing `Tensor` inline in `Owned` and `CallerOwned`
// does not grow the enum and saves one heap allocation per retained tensor
// (tenferro-rs#2635).
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
enum RetentionContainerKind {
    /// Pooled storage owned through an allocation group and one descriptor slot.
    Pooled {
        group: AllocationGroup,
        slot: DescriptorSlot,
    },
    /// A caller-owned value the runtime retains without taking pool ownership.
    ///
    /// The value returns to its owner when the handle drops, and the runtime never
    /// substitutes it for pooled storage.
    CallerOwned { tensor: Tensor },
    /// A whole owned tensor held without a pooled allocation group.
    ///
    /// One retained value holds exactly one tensor, so a group of one gives it
    /// nothing to pool or to share and only costs the group build
    /// (tenferro-rs#2780 item 1). The owned variant keeps the tensor whole and
    /// hands it back unchanged; a leaf's value and its semantic input share this
    /// container through `Arc` and never copy the payload (tenferro-rs#2779).
    Owned { tensor: Tensor },
}

impl RetentionContainerKind {
    fn compute_owner_layout(&self) -> TensorLayout<DynRank> {
        match self {
            Self::Owned { tensor } | Self::CallerOwned { tensor } => tensor_layout(tensor),
            Self::Pooled { group, slot } => group
                .descriptor_layout(*slot)
                .unwrap_or_else(|| unreachable!("a live descriptor has a layout")),
        }
    }
}

impl fmt::Debug for RetainedValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RetainedValue")
            .field("container", &self.container.kind)
            .field("dtype", &self.dtype)
            .field("layout", self.layout())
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
        let kind = if caller_owned || matches!(dtype, DType::External(_)) {
            RetentionContainerKind::CallerOwned { tensor }
        } else {
            RetentionContainerKind::Owned { tensor }
        };
        Self {
            container: Arc::new(RetentionContainer::new(kind)),
            dtype,
            view_layout: None,
        }
    }

    /// Retain one descriptor of an allocation group.
    ///
    /// The handle presents the descriptor's own layout and returns the group to
    /// its pool when it drops, exactly as the pooled container requires.
    #[doc(hidden)]
    pub fn from_group_parts(group: AllocationGroup, slot: DescriptorSlot, dtype: DType) -> Self {
        // Validate eagerly that the descriptor is live, matching the previous
        // invariant that vacant slots fail at retention time.
        debug_assert!(
            group.descriptor_layout(slot).is_some(),
            "a live descriptor has a layout"
        );
        Self {
            container: Arc::new(RetentionContainer::new(RetentionContainerKind::Pooled {
                group,
                slot,
            })),
            dtype,
            view_layout: None,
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
        let view_layout = if &layout == self.container.owner_layout() {
            None
        } else {
            Some(Arc::new(layout))
        };
        Ok(Self {
            container: Arc::clone(&self.container),
            dtype: self.dtype,
            view_layout,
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
            .layout()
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
            self.layout(),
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
            self.layout(),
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
            .layout()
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
        self.view_layout
            .as_deref()
            .unwrap_or_else(|| self.container.owner_layout())
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        if let Some(layout) = self.view_layout.as_deref() {
            return layout.shape();
        }
        match &self.container.kind {
            RetentionContainerKind::Owned { tensor }
            | RetentionContainerKind::CallerOwned { tensor } => tensor.shape(),
            RetentionContainerKind::Pooled { .. } => self.container.owner_layout().shape(),
        }
    }

    /// Return the strides of the presented layout, in element units.
    pub fn strides(&self) -> &[isize] {
        self.layout().strides()
    }

    /// Return the element offset of the presented layout.
    pub fn offset(&self) -> isize {
        self.layout().offset()
    }

    /// Return whether this handle presents the owner's own physical layout.
    pub fn is_owner_layout(&self) -> bool {
        self.view_layout.is_none()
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
        let read = match &self.container.kind {
            RetentionContainerKind::Pooled { group, slot } => TensorRead::from_group(group, *slot)
                .map_err(|error| {
                    Error::runtime_state(
                        "RetainedValue::tensor_read",
                        ErrorPhase::Execution,
                        error.to_string(),
                    )
                })?,
            RetentionContainerKind::CallerOwned { tensor }
            | RetentionContainerKind::Owned { tensor } => TensorRead::from_tensor(tensor),
        };
        let Some(layout) = self.view_layout.as_deref() else {
            return Ok(read);
        };
        read.with_layout(layout.clone()).map_err(|error| {
            Error::runtime_state_source("RetainedValue::relayout", ErrorPhase::Execution, error)
        })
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
        if let Some(view_layout) = self.view_layout.as_deref() {
            let compact_view = view_layout.is_compact_col_major().unwrap_or(false);
            if !compact_view
                || matches!(
                    self.container.kind,
                    RetentionContainerKind::CallerOwned { .. }
                )
            {
                // No slot index names the refusal: the handle presents a view, not
                // one descriptor of a group.
                return Err(RetainedIntoError::Extract {
                    value: self,
                    error: GroupError::NonCompactDescriptor { slot: 0 },
                });
            }
        }
        let Self {
            container,
            dtype,
            view_layout,
        } = self;
        let container = match Arc::try_unwrap(container) {
            Ok(container) => container,
            Err(container) => {
                return Err(RetainedIntoError::Shared(Self {
                    container,
                    dtype,
                    view_layout,
                }))
            }
        };
        let RetentionContainer {
            kind,
            owner_layout: cached_owner_layout,
        } = container;
        match kind {
            RetentionContainerKind::Pooled { group, slot } => Self::extract_group(
                group,
                slot,
                dtype,
                cached_owner_layout,
                view_layout,
                owner_layout,
            ),
            RetentionContainerKind::CallerOwned { tensor } => Ok(tensor),
            RetentionContainerKind::Owned { tensor } if owner_layout => Ok(tensor),
            RetentionContainerKind::Owned { tensor } => {
                // A view over a uniquely held compact owner: re-seat the owner as
                // a one-descriptor group so the slice layout can be applied
                // without copying (tenferro-rs#2023).
                match Tensor::pack_into_group(vec![tensor]) {
                    Ok((group, slots)) => Self::extract_group(
                        group,
                        slots[0],
                        dtype,
                        cached_owner_layout,
                        view_layout,
                        false,
                    ),
                    Err(error) => unreachable!("an owned host tensor has a group: {error}"),
                }
            }
        }
    }

    /// Extract a uniquely held group descriptor, presenting `view_layout` over the
    /// retained root when it differs from the descriptor's own.
    #[allow(clippy::result_large_err)]
    fn extract_group(
        group: AllocationGroup,
        slot: DescriptorSlot,
        dtype: DType,
        cached_owner_layout: OnceLock<Box<TensorLayout<DynRank>>>,
        view_layout: Option<Arc<TensorLayout<DynRank>>>,
        owner_layout: bool,
    ) -> std::result::Result<Tensor, RetainedIntoError> {
        let extracted = if owner_layout {
            Tensor::from_group(group, slot)
        } else {
            let layout = view_layout
                .as_deref()
                .expect("a non-owner layout carries its view layout");
            // A compact slice of a uniquely held root: the owner is handed back
            // presenting the slice layout, so the whole root survives and the
            // descriptor still bounds writes (tenferro-rs#2023).
            Tensor::from_group_with_layout(group, slot, layout)
        };
        extracted.map_err(|(group, error)| RetainedIntoError::Extract {
            value: Self {
                container: Arc::new(RetentionContainer {
                    kind: RetentionContainerKind::Pooled { group, slot },
                    owner_layout: cached_owner_layout,
                }),
                dtype,
                view_layout,
            },
            error,
        })
    }
}

#[cfg(test)]
mod tests;
