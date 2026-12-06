use num_complex::{Complex32, Complex64};
use std::mem::align_of;
use std::mem::size_of;

use tenferro_tensor::Error as TensorError;
use tenferro_tensor::{
    AllocationDomainId, DType, Placement, ShapeVec, StrideVec, Tensor, TensorRead, TensorScalar,
    TensorView, TypedTensor, TypedTensorView,
};

use crate::runtime::LayoutClass;

const COMPACT_COL_MAJOR_LAYOUT: &str = "tenferro.layout.compact-col-major.v1";
const STRIDED_LAYOUT: &str = "tenferro.layout.strided.v1";

/// Value-free metadata signature for a tensor input.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
/// use tenferro_tensor::Placement;
///
/// let entry = InputSignatureEntry::new(
///     DType::F64,
///     [2_usize].into_iter().collect(),
///     Placement::default(),
///     LayoutClass::new("tenferro.layout.strided")?,
///     [1_isize].into_iter().collect(),
///     Some(3),
/// )?;
/// assert_eq!(entry.dtype(), DType::F64);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct InputSignatureEntry {
    pub(in crate::runtime) dtype: DType,
    pub(in crate::runtime) shape: ShapeVec,
    pub(in crate::runtime) placement: Placement,
    pub(in crate::runtime) layout_class: LayoutClass,
    pub(in crate::runtime) strides: StrideVec,
    pub(in crate::runtime) alignment_log2: Option<u8>,
    pub(in crate::runtime) backend_family: Option<&'static str>,
    pub(in crate::runtime) allocation_domain: Option<AllocationDomainId>,
}

#[derive(Clone, Copy)]
struct InputPhysicalIdentity {
    backend_family: Option<&'static str>,
    allocation_domain: Option<AllocationDomainId>,
}

impl InputSignatureEntry {
    pub(in crate::runtime) fn is_compact_host(&self) -> bool {
        self.layout_class.as_str() == COMPACT_COL_MAJOR_LAYOUT
            && matches!(
                self.placement.memory_kind,
                tenferro_tensor::MemoryKind::PinnedHost | tenferro_tensor::MemoryKind::UnpinnedHost
            )
            && self.backend_family.is_none()
            && !matches!(self.dtype, DType::External(_))
    }

    /// Build one value-free input signature entry.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
    /// use tenferro_tensor::Placement;
    ///
    /// let entry = InputSignatureEntry::new(
    ///     DType::I32,
    ///     [4_usize].into_iter().collect(),
    ///     Placement::default(),
    ///     LayoutClass::new("tenferro.layout.compact")?,
    ///     [1_isize].into_iter().collect(),
    ///     None,
    /// )?;
    /// assert_eq!(entry.shape(), &[4]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`InputSignatureError::ShapeStrideRankMismatch`] when shape and
    /// stride ranks differ, or [`InputSignatureError::InvalidAlignmentClass`]
    /// when `alignment_log2` is outside the finite `usize` alignment lattice.
    pub fn new(
        dtype: DType,
        shape: ShapeVec,
        placement: Placement,
        layout_class: LayoutClass,
        strides: StrideVec,
        alignment_log2: Option<u8>,
    ) -> Result<Self, InputSignatureError> {
        validate_entry(&shape, &strides, alignment_log2)?;
        Ok(Self {
            dtype,
            shape,
            placement,
            layout_class,
            strides,
            alignment_log2,
            backend_family: None,
            allocation_domain: None,
        })
    }

    fn from_validated_metadata(
        dtype: DType,
        shape: ShapeVec,
        placement: Placement,
        layout_class: LayoutClass,
        strides: StrideVec,
        alignment_log2: Option<u8>,
        physical_identity: InputPhysicalIdentity,
    ) -> Self {
        Self {
            dtype,
            shape,
            placement,
            layout_class,
            strides,
            alignment_log2,
            backend_family: physical_identity.backend_family,
            allocation_domain: physical_identity.allocation_domain,
        }
    }

    fn matches_read(&self, read: &TensorRead<'_>) -> bool {
        if self.dtype != read.dtype()
            || self.shape.as_slice() != read.shape()
            || self.backend_family != read.backend_family()
            || self.allocation_domain != read.allocation_domain()
            || self.alignment_log2 != read_alignment_log2(read)
            || self.placement != *read_placement_ref(read)
        {
            return false;
        }
        let Ok(compact) = read.is_col_major_contiguous() else {
            return false;
        };
        let class = if compact {
            COMPACT_COL_MAJOR_LAYOUT
        } else {
            STRIDED_LAYOUT
        };
        if self.layout_class.as_str() != class {
            return false;
        }
        match read {
            TensorRead::Tensor(tensor) => {
                // An owned tensor's strides are the column-major strides of its shape.
                let mut stride = 1isize;
                for (&extent, &have) in tensor.shape().iter().zip(self.strides.iter()) {
                    if have != stride {
                        return false;
                    }
                    let Some(next) = isize::try_from(extent)
                        .ok()
                        .and_then(|extent| stride.checked_mul(extent))
                    else {
                        return false;
                    };
                    stride = next;
                }
                self.strides.len() == tensor.shape().len()
            }
            TensorRead::View(view) => self.strides.as_slice() == view.strides(),
        }
    }

    /// Return the dtype component.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
    /// use tenferro_tensor::Placement;
    ///
    /// let entry = InputSignatureEntry::new(
    ///     DType::Bool,
    ///     [1_usize].into_iter().collect(),
    ///     Placement::default(),
    ///     LayoutClass::new("tenferro.layout.strided")?,
    ///     [1_isize].into_iter().collect(),
    ///     None,
    /// )?;
    /// assert_eq!(entry.dtype(), DType::Bool);
    /// # Ok(())
    /// # }
    /// ```
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Return the shape component.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
    /// use tenferro_tensor::Placement;
    ///
    /// let entry = InputSignatureEntry::new(
    ///     DType::F64,
    ///     [2_usize, 3].into_iter().collect(),
    ///     Placement::default(),
    ///     LayoutClass::new("tenferro.layout.strided")?,
    ///     [1_isize, 2].into_iter().collect(),
    ///     None,
    /// )?;
    /// assert_eq!(entry.shape(), &[2, 3]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the placement metadata component.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
    /// use tenferro_tensor::{MemoryKind, Placement};
    ///
    /// let entry = InputSignatureEntry::new(
    ///     DType::F64,
    ///     [1_usize].into_iter().collect(),
    ///     Placement::default(),
    ///     LayoutClass::new("tenferro.layout.strided")?,
    ///     [1_isize].into_iter().collect(),
    ///     None,
    /// )?;
    /// assert_eq!(entry.placement().memory_kind, MemoryKind::UnpinnedHost);
    /// # Ok(())
    /// # }
    /// ```
    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    /// Return the layout class component.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
    /// use tenferro_tensor::Placement;
    ///
    /// let layout = LayoutClass::new("tenferro.layout.strided")?;
    /// let entry = InputSignatureEntry::new(
    ///     DType::F64,
    ///     [1_usize].into_iter().collect(),
    ///     Placement::default(),
    ///     layout.clone(),
    ///     [1_isize].into_iter().collect(),
    ///     None,
    /// )?;
    /// assert_eq!(entry.layout_class(), &layout);
    /// # Ok(())
    /// # }
    /// ```
    pub fn layout_class(&self) -> &LayoutClass {
        &self.layout_class
    }

    /// Return the stride metadata component.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
    /// use tenferro_tensor::Placement;
    ///
    /// let entry = InputSignatureEntry::new(
    ///     DType::F64,
    ///     [2_usize].into_iter().collect(),
    ///     Placement::default(),
    ///     LayoutClass::new("tenferro.layout.strided")?,
    ///     [2_isize].into_iter().collect(),
    ///     None,
    /// )?;
    /// assert_eq!(entry.strides(), &[2]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// Return the known alignment class, if available.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
    /// use tenferro_tensor::Placement;
    ///
    /// let entry = InputSignatureEntry::new(
    ///     DType::F64,
    ///     [1_usize].into_iter().collect(),
    ///     Placement::default(),
    ///     LayoutClass::new("tenferro.layout.strided")?,
    ///     [1_isize].into_iter().collect(),
    ///     Some(3),
    /// )?;
    /// assert_eq!(entry.alignment_log2(), Some(3));
    /// # Ok(())
    /// # }
    /// ```
    pub fn alignment_log2(&self) -> Option<u8> {
        self.alignment_log2
    }

    pub(in crate::runtime) fn backend_family(&self) -> Option<&'static str> {
        self.backend_family
    }

    pub(in crate::runtime) fn allocation_domain(&self) -> Option<AllocationDomainId> {
        self.allocation_domain
    }

    pub(crate) fn logical_retained_bytes(&self) -> Option<usize> {
        checked_sum([
            heap_backed_bytes::<usize>(self.shape.is_heap(), self.shape.len())?,
            heap_backed_bytes::<isize>(self.strides.is_heap(), self.strides.len())?,
        ])
    }
}

/// Value-free signature of all tensor inputs for one prepare request.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::InputSignature;
///
/// let signature = InputSignature::new(Vec::new());
/// assert!(signature.entries().is_empty());
/// ```
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct InputSignature {
    entries: Vec<InputSignatureEntry>,
}

impl InputSignature {
    /// Build a signature from already prepared entries.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::InputSignature;
    ///
    /// let signature = InputSignature::new(Vec::new());
    /// assert_eq!(signature.entries().len(), 0);
    /// ```
    pub fn new(entries: Vec<InputSignatureEntry>) -> Self {
        Self { entries }
    }

    /// Build a value-free signature from borrowed tensor reads.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{InputSignature, TensorRead, Tensor};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let signature = InputSignature::from_reads(&[TensorRead::from_tensor(&tensor)])?;
    /// assert_eq!(signature.entries()[0].shape(), &[2]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`InputSignatureError::TensorMetadata`] with the original typed
    /// tensor metadata error when shape, stride, or compactness metadata cannot
    /// be read.
    pub fn from_reads(reads: &[TensorRead<'_>]) -> Result<Self, InputSignatureError> {
        let mut entries = Vec::with_capacity(reads.len());
        for (input, read) in reads.iter().enumerate() {
            let strides = read
                .strides()
                .map_err(|source| InputSignatureError::TensorMetadata { input, source })?;
            let compact = read
                .is_col_major_contiguous()
                .map_err(|source| InputSignatureError::TensorMetadata { input, source })?;
            let shape = read.shape().iter().copied().collect();
            entries.push(InputSignatureEntry::from_validated_metadata(
                read.dtype(),
                shape,
                read_placement(read),
                layout_class(compact),
                strides.into_iter().collect(),
                read_alignment_log2(read),
                InputPhysicalIdentity {
                    backend_family: read.backend_family(),
                    allocation_domain: read.allocation_domain(),
                },
            ));
        }
        Ok(Self { entries })
    }

    /// Whether `reads` has exactly this signature, without building one.
    ///
    /// Equivalent to `InputSignature::from_reads(reads).is_ok_and(|s| s == *self)`
    /// but compares dtype, shape, placement, layout class, strides, alignment,
    /// backend family and allocation domain entry by entry and allocates
    /// nothing. Metadata that cannot be read counts as a mismatch, so the
    /// caller's slow path reports the typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{InputSignature, Tensor, TensorRead};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let b = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
    /// let signature = InputSignature::from_reads(&[TensorRead::from_tensor(&a)])?;
    /// assert!(signature.matches_reads(&[TensorRead::from_tensor(&a)]));
    /// assert!(!signature.matches_reads(&[TensorRead::from_tensor(&b)]));
    /// # Ok(())
    /// # }
    /// ```
    pub fn matches_reads(&self, reads: &[TensorRead<'_>]) -> bool {
        self.entries.len() == reads.len()
            && self
                .entries
                .iter()
                .zip(reads)
                .all(|(entry, read)| entry.matches_read(read))
    }

    /// Return the per-input entries.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::InputSignature;
    ///
    /// assert!(InputSignature::new(Vec::new()).entries().is_empty());
    /// ```
    pub fn entries(&self) -> &[InputSignatureEntry] {
        &self.entries
    }

    pub(crate) fn logical_retained_bytes(&self) -> Option<usize> {
        checked_sum([
            self.entries
                .len()
                .checked_mul(size_of::<InputSignatureEntry>())?,
            checked_sum_options(
                self.entries
                    .iter()
                    .map(InputSignatureEntry::logical_retained_bytes),
            )?,
        ])
    }
}

fn heap_backed_bytes<T>(heap_backed: bool, len: usize) -> Option<usize> {
    if heap_backed {
        len.checked_mul(size_of::<T>())
    } else {
        Some(0)
    }
}

fn checked_sum(values: impl IntoIterator<Item = usize>) -> Option<usize> {
    values
        .into_iter()
        .try_fold(0usize, |sum, value| sum.checked_add(value))
}

fn checked_sum_options(values: impl IntoIterator<Item = Option<usize>>) -> Option<usize> {
    values
        .into_iter()
        .try_fold(0usize, |sum, value| sum.checked_add(value?))
}

fn validate_entry(
    shape: &[usize],
    strides: &[isize],
    alignment_log2: Option<u8>,
) -> Result<(), InputSignatureError> {
    if shape.len() != strides.len() {
        return Err(InputSignatureError::ShapeStrideRankMismatch {
            rank: shape.len(),
            stride_count: strides.len(),
        });
    }
    if let Some(alignment_log2) = alignment_log2
        && u32::from(alignment_log2) >= usize::BITS
    {
        return Err(InputSignatureError::InvalidAlignmentClass { alignment_log2 });
    }
    Ok(())
}

pub(in crate::runtime) fn read_placement(read: &TensorRead<'_>) -> Placement {
    match read {
        TensorRead::Tensor(tensor) => tensor.placement().clone(),
        TensorRead::View(view) => view_placement(view),
    }
}

fn read_placement_ref<'r>(read: &'r TensorRead<'_>) -> &'r Placement {
    match read {
        TensorRead::Tensor(tensor) => tensor.placement(),
        TensorRead::View(view) => match view {
            TensorView::F32(view) => view.placement(),
            TensorView::F64(view) => view.placement(),
            TensorView::I32(view) => view.placement(),
            TensorView::I64(view) => view.placement(),
            TensorView::Bool(view) => view.placement(),
            TensorView::C32(view) => view.placement(),
            TensorView::C64(view) => view.placement(),
        },
    }
}

fn view_placement(view: &TensorView<'_>) -> Placement {
    match view {
        TensorView::F32(view) => view.placement().clone(),
        TensorView::F64(view) => view.placement().clone(),
        TensorView::I32(view) => view.placement().clone(),
        TensorView::I64(view) => view.placement().clone(),
        TensorView::Bool(view) => view.placement().clone(),
        TensorView::C32(view) => view.placement().clone(),
        TensorView::C64(view) => view.placement().clone(),
    }
}

pub(in crate::runtime) fn layout_class(compact: bool) -> LayoutClass {
    let value = if compact {
        COMPACT_COL_MAJOR_LAYOUT
    } else {
        STRIDED_LAYOUT
    };
    LayoutClass::runtime_created(value)
}

fn read_alignment_log2(read: &TensorRead<'_>) -> Option<u8> {
    match read {
        TensorRead::Tensor(tensor) => tensor_alignment_log2(tensor),
        TensorRead::View(view) => view_alignment_log2(view),
    }
}

fn tensor_alignment_log2(tensor: &Tensor) -> Option<u8> {
    match tensor.dtype() {
        DType::F32 => tensor
            .as_typed::<f32>()
            .and_then(typed_tensor_alignment_log2),
        DType::F64 => tensor
            .as_typed::<f64>()
            .and_then(typed_tensor_alignment_log2),
        DType::I32 => tensor
            .as_typed::<i32>()
            .and_then(typed_tensor_alignment_log2),
        DType::I64 => tensor
            .as_typed::<i64>()
            .and_then(typed_tensor_alignment_log2),
        DType::Bool => tensor
            .as_typed::<bool>()
            .and_then(typed_tensor_alignment_log2),
        DType::C32 => tensor
            .as_typed::<Complex32>()
            .and_then(typed_tensor_alignment_log2),
        DType::C64 => tensor
            .as_typed::<Complex64>()
            .and_then(typed_tensor_alignment_log2),
        // A caller-owned payload's owner declares its own alignment, which is also
        // what the accessor falls back to when the tag and the runtime dtype differ.
        DType::External(_) => None,
    }
}

fn typed_tensor_alignment_log2<T: TensorScalar>(tensor: &TypedTensor<T>) -> Option<u8> {
    if tensor.backend_family().is_some() {
        return None;
    }
    if shape_is_empty(tensor.shape()) {
        return Some(type_alignment_log2::<T>());
    }
    tensor
        .host_data()
        .ok()
        .map(|data| pointer_alignment_log2::<T>(data.as_ptr()))
}

fn view_alignment_log2(view: &TensorView<'_>) -> Option<u8> {
    match view {
        TensorView::F32(view) => typed_view_alignment_log2(view),
        TensorView::F64(view) => typed_view_alignment_log2(view),
        TensorView::I32(view) => typed_view_alignment_log2(view),
        TensorView::I64(view) => typed_view_alignment_log2(view),
        TensorView::Bool(view) => typed_view_alignment_log2(view),
        TensorView::C32(view) => typed_view_alignment_log2(view),
        TensorView::C64(view) => typed_view_alignment_log2(view),
    }
}

fn typed_view_alignment_log2<T: TensorScalar + 'static>(
    view: &TypedTensorView<'_, T>,
) -> Option<u8> {
    if view.backend_family().is_some() {
        return None;
    }
    if shape_is_empty(view.shape()) {
        return Some(type_alignment_log2::<T>());
    }
    view.host_storage().ok().map(|data| {
        let pointer = data.as_ptr().wrapping_offset(view.offset());
        pointer_alignment_log2::<T>(pointer)
    })
}

fn shape_is_empty(shape: &[usize]) -> bool {
    shape.contains(&0)
}

fn type_alignment_log2<T>() -> u8 {
    align_of::<T>().trailing_zeros().min(usize::BITS - 1) as u8
}

fn pointer_alignment_log2<T>(pointer: *const T) -> u8 {
    (pointer as usize)
        .trailing_zeros()
        .min(align_of::<T>().trailing_zeros())
        .min(usize::BITS - 1) as u8
}

/// Reports failures while building value-free input signatures.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{DType, InputSignatureEntry, LayoutClass};
/// use tenferro_tensor::Placement;
///
/// let error = InputSignatureEntry::new(
///     DType::F64,
///     [2_usize].into_iter().collect(),
///     Placement::default(),
///     LayoutClass::new("tenferro.layout.strided").unwrap(),
///     [1_isize, 2].into_iter().collect(),
///     None,
/// )
/// .unwrap_err();
/// assert!(matches!(error, tenferro_runtime::InputSignatureError::ShapeStrideRankMismatch { .. }));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum InputSignatureError {
    /// Shape rank and stride rank disagree.
    #[error("shape rank {rank} does not match stride count {stride_count}")]
    ShapeStrideRankMismatch {
        /// Number of shape axes.
        rank: usize,
        /// Number of stride axes.
        stride_count: usize,
    },
    /// The alignment class is outside the finite `usize` alignment lattice.
    #[error("alignment class {alignment_log2} is outside the usize alignment lattice")]
    InvalidAlignmentClass {
        /// Base-2 logarithm of the requested alignment.
        alignment_log2: u8,
    },
    /// Tensor metadata could not be read for an input.
    #[error("input {input} metadata is unavailable")]
    TensorMetadata {
        /// Input position in the prepare request.
        input: usize,
        /// Original typed tensor error.
        source: TensorError,
    },
}
