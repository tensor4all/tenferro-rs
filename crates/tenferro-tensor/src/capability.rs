//! Backend operation capability descriptors.
//!
//! # Examples
//!
//! ```rust
//! use tenferro_core_ops::PrimitiveOpKind;
//! use tenferro_tensor::{capability_output_dtype, DType};
//!
//! assert_eq!(
//!     capability_output_dtype(PrimitiveOpKind::Compare, DType::F64),
//!     Some(DType::Bool)
//! );
//! ```

use std::fmt;
use std::sync::OnceLock;

use tenferro_core_ops::{descriptor, DTypePolicy, PrimitiveOpKind};

use crate::DType;

/// Stable backend identifier used by capability descriptors.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::BackendId;
///
/// assert_eq!(BackendId::Cuda.as_str(), "cuda");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BackendId {
    Cpu,
    Cuda,
    WebGpu,
    Other(&'static str),
}

impl BackendId {
    /// Return the stable backend name used in diagnostics and generated docs.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::BackendId;
    ///
    /// assert_eq!(BackendId::Cpu.as_str(), "cpu");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::WebGpu => "webgpu",
            Self::Other(name) => name,
        }
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Three-valued support level for a backend capability axis.
///
/// `FallbackCopy` is intentionally distinct from `Native`: the operation is
/// accepted, but only by materializing through a default/copy path.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::SupportLevel;
///
/// assert!(SupportLevel::Native > SupportLevel::FallbackCopy);
/// assert!(SupportLevel::FallbackCopy.is_supported());
/// assert!(!SupportLevel::Unsupported.is_supported());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SupportLevel {
    Unsupported,
    FallbackCopy,
    Native,
}

impl SupportLevel {
    /// Return whether this level represents any usable implementation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::SupportLevel;
    ///
    /// assert!(SupportLevel::Native.is_supported());
    /// assert!(!SupportLevel::Unsupported.is_supported());
    /// ```
    #[must_use]
    pub const fn is_supported(self) -> bool {
        !matches!(self, Self::Unsupported)
    }
}

/// Axis within an operation capability entry.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::CapabilityAxis;
///
/// let axis = CapabilityAxis::ReadInputs;
/// assert_eq!(format!("{axis:?}"), "ReadInputs");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CapabilityAxis {
    OwnedResult,
    ReadInputs,
    WriteOutput,
    StridedOutput,
    Accumulation,
}

/// Query key for a backend capability lookup.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::PrimitiveOpKind;
/// use tenferro_tensor::{CapabilityQuery, DType};
///
/// let query = CapabilityQuery::new(PrimitiveOpKind::Add, DType::F32);
/// assert_eq!(query.dtype, DType::F32);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapabilityQuery {
    pub op: PrimitiveOpKind,
    pub dtype: DType,
}

impl CapabilityQuery {
    /// Build a capability lookup key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_core_ops::PrimitiveOpKind;
    /// use tenferro_tensor::{CapabilityQuery, DType};
    ///
    /// assert_eq!(
    ///     CapabilityQuery::new(PrimitiveOpKind::Mul, DType::I64).op,
    ///     PrimitiveOpKind::Mul
    /// );
    /// ```
    #[must_use]
    pub const fn new(op: PrimitiveOpKind, dtype: DType) -> Self {
        Self { op, dtype }
    }
}

/// One backend capability entry for a primitive op and input dtype.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::PrimitiveOpKind;
/// use tenferro_tensor::{
///     BackendId, CapabilityAxis, DType, OperationCapability, SupportLevel,
/// };
///
/// let entry = OperationCapability {
///     backend: BackendId::Cpu,
///     op: PrimitiveOpKind::Add,
///     dtype: DType::F64,
///     output_dtype: DType::F64,
///     result: SupportLevel::Native,
///     read_inputs: SupportLevel::Native,
///     write_output: SupportLevel::Native,
///     strided_output: SupportLevel::Native,
///     accumulation: SupportLevel::Unsupported,
/// };
/// assert_eq!(entry.axis(CapabilityAxis::OwnedResult), SupportLevel::Native);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperationCapability {
    pub backend: BackendId,
    pub op: PrimitiveOpKind,
    pub dtype: DType,
    pub output_dtype: DType,
    pub result: SupportLevel,
    pub read_inputs: SupportLevel,
    pub write_output: SupportLevel,
    pub strided_output: SupportLevel,
    pub accumulation: SupportLevel,
}

impl OperationCapability {
    /// Return the support level for one capability axis.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_core_ops::PrimitiveOpKind;
    /// use tenferro_tensor::{
    ///     BackendId, CapabilityAxis, DType, OperationCapability, SupportLevel,
    /// };
    ///
    /// let entry = OperationCapability {
    ///     backend: BackendId::Cuda,
    ///     op: PrimitiveOpKind::ReduceSum,
    ///     dtype: DType::I32,
    ///     output_dtype: DType::I32,
    ///     result: SupportLevel::Native,
    ///     read_inputs: SupportLevel::FallbackCopy,
    ///     write_output: SupportLevel::Unsupported,
    ///     strided_output: SupportLevel::Unsupported,
    ///     accumulation: SupportLevel::Unsupported,
    /// };
    /// assert_eq!(entry.axis(CapabilityAxis::ReadInputs), SupportLevel::FallbackCopy);
    /// ```
    #[must_use]
    pub const fn axis(&self, axis: CapabilityAxis) -> SupportLevel {
        match axis {
            CapabilityAxis::OwnedResult => self.result,
            CapabilityAxis::ReadInputs => self.read_inputs,
            CapabilityAxis::WriteOutput => self.write_output,
            CapabilityAxis::StridedOutput => self.strided_output,
            CapabilityAxis::Accumulation => self.accumulation,
        }
    }
}

/// Resolve one operation/dtype entry against a backend capability table.
///
/// This is the single lookup rule behind [`TensorBackendCapability::capability`].
/// Backends and their operation kernels call it directly so a support decision
/// is spelled once instead of re-implemented next to each table.
///
/// `axis` selects the capability axis the caller needs: `None` returns the
/// declared entry without judging it, `Some(_)` returns it only when that axis
/// reports support.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::PrimitiveOpKind;
/// use tenferro_tensor::{
///     capability_entry, BackendId, CapabilityAxis, CapabilityQuery, DType,
///     OperationCapability, SupportLevel,
/// };
///
/// const ENTRIES: &[OperationCapability] = &[OperationCapability {
///     backend: BackendId::Cpu,
///     op: PrimitiveOpKind::Exp,
///     dtype: DType::F64,
///     output_dtype: DType::F64,
///     result: SupportLevel::Native,
///     read_inputs: SupportLevel::Native,
///     write_output: SupportLevel::Unsupported,
///     strided_output: SupportLevel::Unsupported,
///     accumulation: SupportLevel::Unsupported,
/// }];
/// let query = CapabilityQuery::new(PrimitiveOpKind::Exp, DType::F64);
///
/// assert!(capability_entry(ENTRIES, BackendId::Cpu, query, Some(CapabilityAxis::ReadInputs)).is_some());
/// assert!(capability_entry(ENTRIES, BackendId::Cpu, query, Some(CapabilityAxis::WriteOutput)).is_none());
/// assert!(capability_entry(ENTRIES, BackendId::Cuda, query, None).is_none());
/// ```
#[must_use]
pub fn capability_entry(
    entries: &[OperationCapability],
    backend: BackendId,
    query: CapabilityQuery,
    axis: Option<CapabilityAxis>,
) -> Option<OperationCapability> {
    entries
        .iter()
        .copied()
        .find(|entry| {
            entry.backend == backend && entry.op == query.op && entry.dtype == query.dtype
        })
        .filter(|entry| axis.is_none_or(|axis| entry.axis(axis).is_supported()))
}

const DTYPE_COUNT: usize = 7;
const CAPABILITY_SLOTS: usize = PrimitiveOpKind::COUNT * DTYPE_COUNT;
const MISSING_SLOT: u16 = u16::MAX;
const STATIC_INDEX_CACHE_SLOTS: usize = 8;

struct StaticCapabilityIndex {
    entries_ptr: usize,
    entries_len: usize,
    backend: BackendId,
    index: [u16; CAPABILITY_SLOTS],
}

static STATIC_INDEX_CACHE: [OnceLock<StaticCapabilityIndex>; STATIC_INDEX_CACHE_SLOTS] =
    [const { OnceLock::new() }; STATIC_INDEX_CACHE_SLOTS];

#[inline]
const fn static_dtype_slot(dtype: DType) -> Option<usize> {
    match dtype {
        DType::F32 => Some(0),
        DType::F64 => Some(1),
        DType::I32 => Some(2),
        DType::I64 => Some(3),
        DType::Bool => Some(4),
        DType::C32 => Some(5),
        DType::C64 => Some(6),
        DType::External(_) => None,
    }
}

fn build_static_index(
    entries: &'static [OperationCapability],
    backend: BackendId,
) -> StaticCapabilityIndex {
    let mut index = [MISSING_SLOT; CAPABILITY_SLOTS];
    for (i, entry) in entries.iter().enumerate() {
        if i >= MISSING_SLOT as usize {
            break;
        }
        if entry.backend == backend
            && let Some(d) = static_dtype_slot(entry.dtype)
        {
            let slot = entry.op.as_index() * DTYPE_COUNT + d;
            if index[slot] == MISSING_SLOT {
                index[slot] = i as u16;
            }
        }
    }
    StaticCapabilityIndex {
        entries_ptr: entries.as_ptr() as usize,
        entries_len: entries.len(),
        backend,
        index,
    }
}

/// O(1) indexed capability lookup for a `'static` backend capability table,
/// built once per `(entries, backend)` table (`tenferro-rs#3146`).
fn lookup_static_capability(
    entries: &'static [OperationCapability],
    backend: BackendId,
    query: CapabilityQuery,
    axis: Option<CapabilityAxis>,
) -> Option<OperationCapability> {
    if entries.len() >= MISSING_SLOT as usize {
        return capability_entry(entries, backend, query, axis);
    }
    // An externally defined scalar has no slot in the static table, so a custom
    // backend that declares one keeps going through the scan (#3146).
    let Some(dtype_slot) = static_dtype_slot(query.dtype) else {
        return capability_entry(entries, backend, query, axis);
    };
    let ptr = entries.as_ptr() as usize;
    let len = entries.len();
    for cache_slot in &STATIC_INDEX_CACHE {
        if let Some(cached) = cache_slot.get() {
            if cached.entries_ptr == ptr && cached.entries_len == len && cached.backend == backend {
                let idx = cached.index[query.op.as_index() * DTYPE_COUNT + dtype_slot];
                if idx == MISSING_SLOT {
                    return None;
                }
                let entry = entries[usize::from(idx)];
                return axis
                    .is_none_or(|a| entry.axis(a).is_supported())
                    .then_some(entry);
            }
            continue;
        }
        let built = cache_slot.get_or_init(|| build_static_index(entries, backend));
        if built.entries_ptr == ptr && built.entries_len == len && built.backend == backend {
            let idx = built.index[query.op.as_index() * DTYPE_COUNT + dtype_slot];
            if idx == MISSING_SLOT {
                return None;
            }
            let entry = entries[usize::from(idx)];
            return axis
                .is_none_or(|a| entry.axis(a).is_supported())
                .then_some(entry);
        }
    }
    capability_entry(entries, backend, query, axis)
}

/// Backend capability query surface.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::PrimitiveOpKind;
/// use tenferro_tensor::{
///     BackendId, CapabilityQuery, DType, OperationCapability, SupportLevel,
///     TensorBackendCapability,
/// };
///
/// struct Backend;
///
/// const ENTRIES: &[OperationCapability] = &[OperationCapability {
///     backend: BackendId::Cpu,
///     op: PrimitiveOpKind::Add,
///     dtype: DType::F32,
///     output_dtype: DType::F32,
///     result: SupportLevel::Native,
///     read_inputs: SupportLevel::Native,
///     write_output: SupportLevel::Native,
///     strided_output: SupportLevel::Native,
///     accumulation: SupportLevel::Unsupported,
/// }];
///
/// impl TensorBackendCapability for Backend {
///     fn backend_id(&self) -> BackendId { BackendId::Cpu }
///     fn capabilities(&self) -> &'static [OperationCapability] { ENTRIES }
/// }
///
/// assert!(Backend
///     .capability(CapabilityQuery::new(PrimitiveOpKind::Add, DType::F32))
///     .is_some());
/// ```
pub trait TensorBackendCapability {
    fn backend_id(&self) -> BackendId;
    fn capabilities(&self) -> &'static [OperationCapability];

    /// Look up one operation/dtype capability for this backend.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_core_ops::PrimitiveOpKind;
    /// use tenferro_tensor::{
    ///     BackendId, CapabilityQuery, DType, OperationCapability, SupportLevel,
    ///     TensorBackendCapability,
    /// };
    ///
    /// struct Backend;
    /// const ENTRIES: &[OperationCapability] = &[OperationCapability {
    ///     backend: BackendId::Cpu,
    ///     op: PrimitiveOpKind::Mul,
    ///     dtype: DType::I64,
    ///     output_dtype: DType::I64,
    ///     result: SupportLevel::Native,
    ///     read_inputs: SupportLevel::Native,
    ///     write_output: SupportLevel::Unsupported,
    ///     strided_output: SupportLevel::Unsupported,
    ///     accumulation: SupportLevel::Unsupported,
    /// }];
    /// impl TensorBackendCapability for Backend {
    ///     fn backend_id(&self) -> BackendId { BackendId::Cpu }
    ///     fn capabilities(&self) -> &'static [OperationCapability] { ENTRIES }
    /// }
    ///
    /// let entry = Backend
    ///     .capability(CapabilityQuery::new(PrimitiveOpKind::Mul, DType::I64))
    ///     .unwrap();
    /// assert_eq!(entry.result, SupportLevel::Native);
    /// ```
    #[must_use]
    fn capability(&self, query: CapabilityQuery) -> Option<OperationCapability> {
        lookup_static_capability(self.capabilities(), self.backend_id(), query, None)
    }
}

/// Return the output dtype allowed by the core op catalog policy for a unary
/// dtype representative.
///
/// `None` means the catalog policy does not admit the queried dtype. Backend
/// descriptors add implementation support on top of this semantic policy.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::PrimitiveOpKind;
/// use tenferro_tensor::{capability_output_dtype, DType};
///
/// assert_eq!(
///     capability_output_dtype(PrimitiveOpKind::Abs, DType::C64),
///     Some(DType::F64)
/// );
/// assert_eq!(
///     capability_output_dtype(PrimitiveOpKind::Pow, DType::I32),
///     Some(DType::I32)
/// );
/// ```
#[must_use]
pub fn capability_output_dtype(op: PrimitiveOpKind, dtype: DType) -> Option<DType> {
    let policy = descriptor(op).dtype_policy;
    match policy {
        DTypePolicy::SameAny => Some(dtype),
        DTypePolicy::SameNumeric => numeric_dtype(dtype).then_some(dtype),
        DTypePolicy::SameFloat => float_dtype(dtype).then_some(dtype),
        DTypePolicy::AbsToReal => match dtype {
            DType::F32 => Some(DType::F32),
            DType::F64 => Some(DType::F64),
            DType::I32 => Some(DType::I32),
            DType::I64 => Some(DType::I64),
            DType::C32 => Some(DType::F32),
            DType::C64 => Some(DType::F64),
            // An externally defined scalar is not in tenferro's operation
            // catalog, so no core operation claims an output dtype for it.
            DType::Bool | DType::External(_) => None,
        },
        DTypePolicy::SameFloatOrComplex => float_or_complex_dtype(dtype).then_some(dtype),
        DTypePolicy::CompareToBool => comparable_dtype(dtype).then_some(DType::Bool),
        DTypePolicy::BoolSelect => Some(dtype),
        DTypePolicy::Convert | DTypePolicy::Shape | DTypePolicy::Constant => Some(dtype),
        // A random operation's output dtype is an attribute of the operation
        // (`RngUniform`, `RngNormal`, `RngInteger`), so the queried dtype is
        // the sample dtype (#2714). Uniform and normal samples are real or
        // complex floats, integer samples are `I32` or `I64`; a key, a bound
        // of a non-sample dtype or a `Bool` is in neither vocabulary.
        DTypePolicy::AttributeFloatOrComplex => float_or_complex_dtype(dtype).then_some(dtype),
        DTypePolicy::AttributeInteger => int_dtype(dtype).then_some(dtype),
        // A key is an `I32[2]` value, so key-derived operations admit only
        // `I32`, whatever dtype a caller asks about (#2714).
        DTypePolicy::Key => (dtype == DType::I32).then_some(DType::I32),
    }
}

const fn numeric_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::C32 | DType::C64
    )
}

const fn int_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::I32 | DType::I64)
}

const fn float_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64)
}

const fn float_or_complex_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
}

const fn comparable_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::Bool
    )
}
