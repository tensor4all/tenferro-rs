//! Validated invocation entry and operation trait (K1–K5, K3a, K3b, O1, O2).

use crate::{
    engine::{Engine, EngineTarget, Execution},
    layout::Layout,
    storage::HostBlock,
    target::{Coeff, Target, TargetMeta, TargetMode, TargetRecord, TargetState},
    tensor::{DType, Element, Tensor, TensorError},
};
use std::{
    any::{Any, TypeId},
    fmt::Debug,
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

static NEXT_SHAPES: AtomicU64 = AtomicU64::new(1);

/// Failure of validation or execution.
///
/// ```
/// use tenferro_core::op::Error;
/// assert_eq!(Error::Shape.to_string(), "invalid operation shape or arity");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid inferred or supplied geometry.
    #[error("invalid operation shape or arity")]
    Shape,
    /// No kernel for this invocation.
    #[error("unsupported invocation")]
    Unsupported,
    /// The call belongs to a different op instance.
    #[error("validated call opened by a different op")]
    WrongOp,
    /// A kernel returned without a complete output.
    #[error("output was not completed")]
    Unwritten,
    /// A target layout is not injective or falls outside its storage.
    #[error("invalid target layout")]
    Layout,
    /// A fresh-only operation was requested on an initialized target.
    #[error("target is not fresh")]
    NotFresh,
    /// An initialized-only operation was requested on a fresh target.
    #[error("target is not initialized")]
    NotInitialised,
    /// Two destination or read spans overlap physically.
    #[error("target overlaps another operand")]
    Overlap,
    /// A combine coefficient is not representable in the output dtype.
    #[error("combine coefficient is not representable in the output dtype")]
    Coefficient,
    /// A submission token belongs to another target.
    #[error("submission token belongs to another target")]
    WrongTarget,
    /// A submission token belongs to an earlier target generation.
    #[error("submission token is stale")]
    StaleToken,
    /// A panic broke this engine; recovery is required.
    #[error("engine broken: {0}")]
    EngineBroken(String),
    /// The tensor cannot be constructed or mapped.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Whether an operation can produce the requested destination directly.
///
/// ```
/// use tenferro_core::op::Support;
/// assert_ne!(Support::Native, Support::WithTemporary);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// The requested result is written without staging a full result.
    Native,
    /// The result needs a temporary for K4, the destination layout or O3.
    WithTemporary,
    /// The invocation is not supported on this target.
    Unsupported,
}

/// How an output may reuse an input's storage (S2, K4).
///
/// ```
/// use tenferro_core::op::AliasKind;
/// assert_eq!(AliasKind::SameLayout, AliasKind::SameLayout);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasKind {
    /// The output keeps the input's layout.
    SameLayout,
    /// The output relabels the input as a compact layout.
    CompactRelabel,
}

impl AliasKind {
    /// Whether an input laid out as `input` can hold the compact `output`.
    fn admits(self, input: &Layout, output: &Layout) -> bool {
        match self {
            Self::SameLayout => input == output,
            // Relabelling keeps every element in place, so the input must
            // store its elements in the order the output will read them.
            Self::CompactRelabel => {
                input.is_compact()
                    && output.is_compact()
                    && input.element_count() == output.element_count()
            }
        }
    }
}

/// Declaration that an output may overwrite an input (S2).
///
/// ```
/// use tenferro_core::op::{Alias, AliasKind};
/// let alias = Alias { input: 0, output: 0, kind: AliasKind::SameLayout };
/// assert_eq!(alias.output, 0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alias {
    /// Input operand index.
    pub input: usize,
    /// Output destination index.
    pub output: usize,
    /// Layout condition for reusing the input storage.
    pub kind: AliasKind,
}

/// Inline dimensions for up to eight axes; larger ranks spill once.
///
/// ```
/// use tenferro_core::op::Dims;
/// let dims = Dims::new(&[2, 3]);
/// assert_eq!(&*dims, &[2, 3]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dims {
    repr: DimsRepr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DimsRepr {
    Inline { len: u8, values: [usize; 8] },
    Spilled(Arc<[usize]>),
}

impl Dims {
    /// Copies dimensions into inline storage, spilling only above rank eight.
    ///
    /// ```
    /// use tenferro_core::op::Dims;
    /// assert_eq!(Dims::new(&[4]).len(), 1);
    /// ```
    pub fn new(values: &[usize]) -> Self {
        if values.len() <= 8 {
            let mut inline = [0_usize; 8];
            inline[..values.len()].copy_from_slice(values);
            Self {
                repr: DimsRepr::Inline {
                    len: values.len() as u8,
                    values: inline,
                },
            }
        } else {
            Self {
                repr: DimsRepr::Spilled(Arc::from(values)),
            }
        }
    }

    /// Returns the dimensions as a slice.
    ///
    /// ```
    /// use tenferro_core::op::Dims;
    /// assert_eq!(Dims::new(&[2]).as_slice(), &[2]);
    /// ```
    pub fn as_slice(&self) -> &[usize] {
        match &self.repr {
            DimsRepr::Inline { len, values } => &values[..*len as usize],
            DimsRepr::Spilled(values) => values,
        }
    }
}

impl Deref for Dims {
    type Target = [usize];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Inferred dtype and shape of one output.
///
/// ```
/// use tenferro_core::{op::{Dims, Meta}, tensor::DType};
/// let meta = Meta { dtype: DType::F64, dims: Dims::new(&[2, 3]) };
/// assert_eq!(&*meta.dims, &[2, 3]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    /// Output dtype.
    pub dtype: DType,
    /// Output dimensions.
    pub dims: Dims,
}

/// A concrete dimension or a symbolic handle owned by [`Shapes`].
///
/// ```
/// use tenferro_core::op::{Dim, Shapes};
/// let mut shapes = Shapes::new();
/// assert_eq!(shapes.dim(4), Dim::Concrete(4));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dim {
    /// A checked concrete size.
    Concrete(usize),
    /// A handle to an expression or input in a [`Shapes`] owner.
    Symbolic {
        /// Owner identity of the [`Shapes`] that created the handle.
        owner: u64,
        /// Expression index inside the owner.
        id: usize,
    },
}

impl Dim {
    /// Returns the concrete value, if this dimension is concrete.
    ///
    /// ```
    /// use tenferro_core::op::Dim;
    /// assert_eq!(Dim::Concrete(3).concrete(), Some(3));
    /// ```
    pub fn concrete(self) -> Option<usize> {
        match self {
            Dim::Concrete(value) => Some(value),
            Dim::Symbolic { .. } => None,
        }
    }
}

/// Guard kind recorded by [`Shapes::same`] and [`Shapes::at_least`].
///
/// ```
/// use tenferro_core::op::GuardKind;
/// assert_ne!(GuardKind::Same, GuardKind::AtLeast);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardKind {
    /// Left and right must be equal.
    Same,
    /// Left must be at least right.
    AtLeast,
}

/// A recorded symbolic shape guard.
///
/// ```
/// use tenferro_core::op::{Dim, GuardKind, ShapeGuard};
/// let guard = ShapeGuard { kind: GuardKind::Same, left: Dim::Concrete(2), right: Dim::Concrete(2) };
/// assert_eq!(guard.kind, GuardKind::Same);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeGuard {
    /// Comparison kind.
    pub kind: GuardKind,
    /// Left operand.
    pub left: Dim,
    /// Right operand.
    pub right: Dim,
}

#[derive(Debug, Clone, Copy)]
enum DimOp {
    Add,
    Sub,
    Mul,
    FloorDiv,
    Min,
    Max,
}

#[allow(dead_code)]
#[derive(Debug)]
enum ShapeExpr {
    SymbolicInput,
    Binary { op: DimOp, left: Dim, right: Dim },
}

/// Shape inference context: concrete arithmetic plus symbolic handles and
/// guards (O2).
///
/// ```
/// use tenferro_core::op::Shapes;
/// let mut shapes = Shapes::new();
/// let a = shapes.dim(2);
/// let b = shapes.dim(3);
/// assert_eq!(shapes.mul(a, b).unwrap(), shapes.dim(6));
/// ```
#[derive(Debug)]
pub struct Shapes {
    owner: u64,
    exprs: Vec<ShapeExpr>,
    guards: Vec<ShapeGuard>,
}

impl Shapes {
    /// Creates an empty shape context.
    ///
    /// ```
    /// let shapes = tenferro_core::op::Shapes::new();
    /// assert!(shapes.guards().is_empty());
    /// ```
    pub fn new() -> Self {
        Self {
            owner: NEXT_SHAPES.fetch_add(1, Ordering::Relaxed),
            exprs: Vec::new(),
            guards: Vec::new(),
        }
    }

    /// Wraps a concrete dimension.
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// let shapes = Shapes::new();
    /// assert_eq!(shapes.dim(5), Dim::Concrete(5));
    /// ```
    pub fn dim(&self, value: usize) -> Dim {
        Dim::Concrete(value)
    }

    /// Creates a symbolic input dimension owned by this context.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// let symbol = shapes.symbolic();
    /// assert!(symbol.concrete().is_none());
    /// ```
    pub fn symbolic(&mut self) -> Dim {
        let id = self.exprs.len();
        self.exprs.push(ShapeExpr::SymbolicInput);
        Dim::Symbolic {
            owner: self.owner,
            id,
        }
    }

    /// Returns the recorded symbolic guards.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// assert_eq!(Shapes::new().guards().len(), 0);
    /// ```
    pub fn guards(&self) -> &[ShapeGuard] {
        &self.guards
    }

    fn check(&self, dim: Dim) -> Result<Option<usize>, Error> {
        match dim {
            Dim::Concrete(value) => Ok(Some(value)),
            Dim::Symbolic { owner, id } => {
                if owner != self.owner || id >= self.exprs.len() {
                    return Err(Error::Shape);
                }
                Ok(None)
            }
        }
    }

    fn binary(&mut self, op: DimOp, left: Dim, right: Dim) -> Result<Dim, Error> {
        let left_value = self.check(left)?;
        let right_value = self.check(right)?;
        if matches!(op, DimOp::FloorDiv) && right_value == Some(0) {
            return Err(Error::Shape);
        }
        if let (Some(a), Some(b)) = (left_value, right_value) {
            let value = match op {
                DimOp::Add => a.checked_add(b),
                DimOp::Sub => a.checked_sub(b),
                DimOp::Mul => a.checked_mul(b),
                DimOp::FloorDiv => {
                    if b == 0 {
                        return Err(Error::Shape);
                    }
                    Some(a / b)
                }
                DimOp::Min => Some(a.min(b)),
                DimOp::Max => Some(a.max(b)),
            }
            .ok_or(Error::Shape)?;
            return Ok(Dim::Concrete(value));
        }
        let id = self.exprs.len();
        self.exprs.push(ShapeExpr::Binary { op, left, right });
        Ok(Dim::Symbolic {
            owner: self.owner,
            id,
        })
    }

    /// Adds two dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on overflow or a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert_eq!(shapes.add(shapes.dim(2), shapes.dim(3)).unwrap(), shapes.dim(5));
    /// ```
    pub fn add(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Add, left, right)
    }

    /// Subtracts two dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on underflow or a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert_eq!(shapes.sub(shapes.dim(5), shapes.dim(3)).unwrap(), shapes.dim(2));
    /// ```
    pub fn sub(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Sub, left, right)
    }

    /// Multiplies two dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on overflow or a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert_eq!(shapes.mul(shapes.dim(4), shapes.dim(3)).unwrap(), shapes.dim(12));
    /// ```
    pub fn mul(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Mul, left, right)
    }

    /// Floor-divides two dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on division by zero or a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert_eq!(shapes.floor_div(shapes.dim(7), shapes.dim(3)).unwrap(), shapes.dim(2));
    /// ```
    pub fn floor_div(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::FloorDiv, left, right)
    }

    /// Returns the smaller of two dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] for a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert_eq!(shapes.min(shapes.dim(2), shapes.dim(3)).unwrap(), shapes.dim(2));
    /// ```
    pub fn min(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Min, left, right)
    }

    /// Returns the larger of two dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] for a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert_eq!(shapes.max(shapes.dim(2), shapes.dim(3)).unwrap(), shapes.dim(3));
    /// ```
    pub fn max(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Max, left, right)
    }

    /// Requires two dimensions to be equal, recording a guard for symbols.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] when both dimensions are concrete and differ,
    /// or for a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert!(shapes.same(shapes.dim(2), shapes.dim(2)).is_ok());
    /// ```
    pub fn same(&mut self, left: Dim, right: Dim) -> Result<(), Error> {
        let a = self.check(left)?;
        let b = self.check(right)?;
        if let (Some(a), Some(b)) = (a, b) {
            if a == b {
                return Ok(());
            }
            return Err(Error::Shape);
        }
        self.guards.push(ShapeGuard {
            kind: GuardKind::Same,
            left,
            right,
        });
        Ok(())
    }

    /// Requires `left >= right`, recording a guard for symbols.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] when both dimensions are concrete and
    /// `left < right`, or for a foreign symbolic handle.
    ///
    /// ```
    /// use tenferro_core::op::Shapes;
    /// let mut shapes = Shapes::new();
    /// assert!(shapes.at_least(shapes.dim(3), shapes.dim(2)).is_ok());
    /// ```
    pub fn at_least(&mut self, left: Dim, right: Dim) -> Result<(), Error> {
        let a = self.check(left)?;
        let b = self.check(right)?;
        if let (Some(a), Some(b)) = (a, b) {
            if a >= b {
                return Ok(());
            }
            return Err(Error::Shape);
        }
        self.guards.push(ShapeGuard {
            kind: GuardKind::AtLeast,
            left,
            right,
        });
        Ok(())
    }
}

impl Default for Shapes {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) struct InlineVec<T, const N: usize> {
    inline: [MaybeUninit<T>; N],
    len: usize,
    spill: Vec<T>,
}

impl<T, const N: usize> InlineVec<T, N> {
    pub(crate) fn new() -> Self {
        Self {
            // SAFETY: an uninitialised array of MaybeUninit is valid.
            inline: unsafe { MaybeUninit::<[MaybeUninit<T>; N]>::uninit().assume_init() },
            len: 0,
            spill: Vec::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.len
        } else {
            self.spill.len()
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn push(&mut self, value: T) {
        if self.spill.is_empty() && self.len < N {
            self.inline[self.len].write(value);
            self.len += 1;
            return;
        }
        if self.spill.is_empty() {
            self.spill.reserve(N + 1);
            for index in 0..self.len {
                // SAFETY: the first `self.len` inline slots are initialized.
                self.spill
                    .push(unsafe { self.inline[index].assume_init_read() });
            }
            self.len = 0;
        }
        self.spill.push(value);
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        if self.spill.is_empty() {
            // SAFETY: the first `self.len` inline slots are initialized.
            unsafe { std::slice::from_raw_parts(self.inline.as_ptr().cast::<T>(), self.len) }
        } else {
            &self.spill
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        if self.spill.is_empty() {
            // SAFETY: the first `self.len` inline slots are initialized.
            unsafe {
                std::slice::from_raw_parts_mut(self.inline.as_mut_ptr().cast::<T>(), self.len)
            }
        } else {
            &mut self.spill
        }
    }

    pub(crate) fn clear(&mut self) {
        if self.spill.is_empty() {
            for index in 0..self.len {
                // SAFETY: initialized slots are dropped exactly once.
                unsafe { self.inline[index].assume_init_drop() };
            }
            self.len = 0;
        } else {
            self.spill.clear();
        }
    }

    pub(crate) fn pop(&mut self) -> Option<T> {
        if !self.spill.is_empty() {
            return self.spill.pop();
        }
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the last inline slot was initialized and is now removed.
        Some(unsafe { self.inline[self.len].assume_init_read() })
    }

    pub(crate) fn into_iter(self) -> InlineIntoIter<T, N> {
        let this = std::mem::ManuallyDrop::new(self);
        let len = this.len;
        // SAFETY: `this` is never dropped; fields are moved exactly once.
        let inline = unsafe { std::ptr::read(&this.inline) };
        let spill = unsafe { std::ptr::read(&this.spill) };
        if spill.is_empty() {
            InlineIntoIter::Inline {
                inline,
                index: 0,
                len,
            }
        } else {
            InlineIntoIter::Spill(spill.into_iter())
        }
    }
}

pub(crate) enum InlineIntoIter<T, const N: usize> {
    Inline {
        inline: [MaybeUninit<T>; N],
        index: usize,
        len: usize,
    },
    Spill(std::vec::IntoIter<T>),
}

impl<T, const N: usize> Iterator for InlineIntoIter<T, N> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            InlineIntoIter::Inline { inline, index, len } => {
                if *index >= *len {
                    return None;
                }
                let value = unsafe { inline[*index].assume_init_read() };
                *index += 1;
                Some(value)
            }
            InlineIntoIter::Spill(iter) => iter.next(),
        }
    }
}

impl<T, const N: usize> Drop for InlineIntoIter<T, N> {
    fn drop(&mut self) {
        if let InlineIntoIter::Inline { inline, index, len } = self {
            for slot in &mut inline[*index..*len] {
                // SAFETY: unyielded slots are still initialized.
                unsafe { slot.assume_init_drop() };
            }
        }
    }
}

impl<T, const N: usize> Drop for InlineVec<T, N> {
    fn drop(&mut self) {
        if self.spill.is_empty() {
            for index in 0..self.len {
                // SAFETY: initialized slots are dropped exactly once.
                unsafe { self.inline[index].assume_init_drop() };
            }
        }
    }
}

impl<T, const N: usize> Deref for InlineVec<T, N> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T, const N: usize> DerefMut for InlineVec<T, N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

/// Entry-owned storage for inferred output metadata (O1).
///
/// ```
/// use tenferro_core::{op::{Dims, Meta, Metas}, tensor::DType};
/// let mut metas = Metas::new();
/// metas.push(Meta { dtype: DType::F64, dims: Dims::new(&[1]) });
/// assert_eq!(metas.len(), 1);
/// ```
pub struct Metas(InlineVec<Meta, 4>);

impl Metas {
    /// Creates empty metadata storage.
    ///
    /// ```
    /// assert!(tenferro_core::op::Metas::new().is_empty());
    /// ```
    pub fn new() -> Self {
        Self(InlineVec::new())
    }

    /// Appends one output metadata entry.
    ///
    /// ```
    /// use tenferro_core::{op::{Dims, Meta, Metas}, tensor::DType};
    /// let mut metas = Metas::new();
    /// metas.push(Meta { dtype: DType::F64, dims: Dims::new(&[1]) });
    /// ```
    pub fn push(&mut self, meta: Meta) {
        self.0.push(meta);
    }

    /// Returns the number of output metadata entries.
    ///
    /// ```
    /// assert_eq!(tenferro_core::op::Metas::new().len(), 0);
    /// ```
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns whether there are no output metadata entries.
    ///
    /// ```
    /// assert!(tenferro_core::op::Metas::new().is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Clears all entries.
    ///
    /// ```
    /// let mut metas = tenferro_core::op::Metas::new();
    /// metas.clear();
    /// ```
    pub fn clear(&mut self) {
        self.0.clear();
    }
}

impl Default for Metas {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for Metas {
    type Target = [Meta];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Metas {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// An operation with validated host outputs.
///
/// ```
/// use tenferro_core::op::Op;
/// fn takes_op(_: &impl Op) {}
/// ```
pub trait Op: Debug + Send + Sync + 'static {
    /// Validates input metadata and writes every output dtype and shape into
    /// the entry's [`Metas`] storage (O1, O2).
    ///
    /// # Errors
    /// Returns [`Error::Shape`] or [`Error::Unsupported`] when the inputs do
    /// not satisfy this operation's arity, dtype, placement or shape rules.
    ///
    /// ```
    /// use tenferro_core::op::{Dims, Meta, Metas, Shapes};
    /// fn infers(cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), tenferro_core::op::Error> {
    ///     let _ = cx;
    ///     y.push(Meta { dtype: x[0].dtype, dims: x[0].dims.clone() });
    ///     Ok(())
    /// }
    /// ```
    fn infer(&self, cx: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error>;
    /// Executes a validated invocation and completes every target.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] when the engine is unavailable, or any
    /// kernel error, including [`Error::Unwritten`] for an incomplete target.
    fn run(&self, call: Call<'_>) -> Result<(), Error>;

    /// Reports whether the complete invocation can write the requested
    /// destinations directly.
    ///
    /// The default stages only `Combine` requests, matching K4's fallback.
    ///
    /// ```
    /// use tenferro_core::op::{Op, Support};
    /// fn support(op: &impl Op, target: &tenferro_core::engine::EngineTarget) -> Support {
    ///     op.support(target, &[], &[])
    /// }
    /// ```
    fn support(&self, _target: &EngineTarget, _inputs: &[Meta], outputs: &[TargetMeta]) -> Support {
        if outputs
            .iter()
            .all(|output| matches!(output.mode, TargetMode::Overwrite))
        {
            Support::Native
        } else {
            Support::WithTemporary
        }
    }

    /// Declares outputs that may reuse an owned input's storage (S2).
    ///
    /// ```
    /// use tenferro_core::op::{Alias, Op};
    /// fn aliases(op: &impl Op) -> &[Alias] { op.aliases() }
    /// ```
    fn aliases(&self) -> &[Alias] {
        &[]
    }
}

/// A single-use invocation bound to the validated operation instance.
///
/// ```
/// use tenferro_core::op::Call;
/// fn takes_call(_: Call<'_>) {}
/// ```
pub struct Call<'a> {
    op: (TypeId, *const ()),
    engine: &'a mut Engine,
    inputs: &'a [Operand<'a>],
    targets: Targets<'a>,
}

/// Validated operand. A donated input is accessible only through its target.
///
/// ```
/// use tenferro_core::op::Operand;
/// let operand = Operand::InTarget { output: 0, conj: false };
/// assert!(matches!(operand, Operand::InTarget { output: 0, .. }));
/// ```
///
/// ```compile_fail
/// use tenferro_core::op::Operand;
/// fn escape(operand: Operand<'_>) -> Operand<'static> { operand }
/// ```
#[derive(Clone, Copy)]
pub enum Operand<'a> {
    /// A read-only tensor and its logical conjugation flag.
    Read { view: &'a Tensor, conj: bool },
    /// Initialized operand storage owned exclusively by an output target.
    InTarget { output: usize, conj: bool },
}

/// Validated targets of one invocation.
///
/// ```
/// use tenferro_core::op::Targets;
/// fn count(targets: &Targets<'_>) -> usize { targets.len() }
/// ```
pub struct Targets<'a>(InlineVec<Target<'a>, 4>);

impl<'a> Deref for Targets<'a> {
    type Target = [Target<'a>];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a> DerefMut for Targets<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

fn identity<O: Op>(op: &O) -> (TypeId, *const ()) {
    (
        TypeId::of::<O>(),
        if size_of::<O>() == 0 {
            ptr::null()
        } else {
            ptr::from_ref(op).cast()
        },
    )
}

impl<'a> Call<'a> {
    /// Consumes the call, exposing its validated resources to the original op.
    ///
    /// # Errors
    /// Returns [`Error::WrongOp`] for a different op type or a different
    /// non-zero-sized instance.
    ///
    /// ```
    /// use tenferro_core::op::{Call, Error, Op};
    /// fn validate(call: Call<'_>, op: &impl Op) -> Result<(), Error> {
    ///     let (_, _, _) = call.open(op)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn open(
        self,
        op: &impl Op,
    ) -> Result<(Execution<'a>, &'a [Operand<'a>], Targets<'a>), Error> {
        if self.op != identity(op) {
            return Err(Error::WrongOp);
        }
        Ok((Execution(self.engine), self.inputs, self.targets))
    }
}

enum Inputs<'a> {
    Borrowed(&'a [&'a Tensor]),
    Owned(Vec<Tensor>),
    Conjugated(&'a Tensor),
    ConjugatedOwned(Tensor),
}

/// Runs an op through the validated entry and publishes one fresh output.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Tensor, Error> {
///     apply(op, e, &[x])
/// }
/// ```
pub fn apply(op: &impl Op, engine: &mut Engine, inputs: &[&Tensor]) -> Result<Tensor, Error> {
    let mut outputs = run_entry::<1>(op, engine, Inputs::Borrowed(inputs), None, &[], true)?;
    outputs.pop().ok_or(Error::Shape)
}

/// Runs an op through the validated entry with owned inputs, donating a
/// suitable input storage when S2 holds.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply_owned, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: Tensor) -> Result<Tensor, Error> {
///     apply_owned(op, e, vec![x])
/// }
/// ```
pub fn apply_owned(
    op: &impl Op,
    engine: &mut Engine,
    inputs: Vec<Tensor>,
) -> Result<Tensor, Error> {
    let mut outputs = run_entry::<1>(op, engine, Inputs::Owned(inputs), None, &[], true)?;
    outputs.pop().ok_or(Error::Shape)
}

/// Runs a single-input op with a logically conjugated borrowed operand.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply_conjugated, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Tensor, Error> {
///     apply_conjugated(op, e, x)
/// }
/// ```
pub fn apply_conjugated(
    op: &impl Op,
    engine: &mut Engine,
    input: &Tensor,
) -> Result<Tensor, Error> {
    let mut outputs = run_entry::<1>(op, engine, Inputs::Conjugated(input), None, &[], true)?;
    outputs.pop().ok_or(Error::Shape)
}

/// Runs a single-input op with a logically conjugated owned operand, allowing donation.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply_owned_conjugated, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: Tensor) -> Result<Tensor, Error> {
///     apply_owned_conjugated(op, e, x)
/// }
/// ```
pub fn apply_owned_conjugated(
    op: &impl Op,
    engine: &mut Engine,
    input: Tensor,
) -> Result<Tensor, Error> {
    let mut outputs = run_entry::<1>(op, engine, Inputs::ConjugatedOwned(input), None, &[], true)?;
    outputs.pop().ok_or(Error::Shape)
}

/// Runs an op through the validated entry and publishes every fresh output.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply_outputs, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Vec<Tensor>, Error> {
///     apply_outputs(op, e, &[x])
/// }
/// ```
pub fn apply_outputs(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
) -> Result<Vec<Tensor>, Error> {
    let outputs = run_entry::<4>(op, engine, Inputs::Borrowed(inputs), None, &[], false)?;
    Ok(outputs.into_iter().collect())
}

/// Runs an op into caller destinations, overwriting every output.
///
/// # Errors
/// Rejects invalid metadata, shapes, overlapping targets, shared or read-only
/// storage, and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{run_into, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor, y: &mut Tensor) -> Result<(), Error> {
///     run_into(op, e, &[x], std::slice::from_mut(y))
/// }
/// ```
pub fn run_into(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
    outputs: &mut [Tensor],
) -> Result<(), Error> {
    let mut modes = InlineVec::<TargetMode, 4>::new();
    for _ in 0..outputs.len() {
        modes.push(TargetMode::Overwrite);
    }
    dispatch_outputs(op, engine, inputs, outputs, modes.as_slice())
}

/// Runs an op into caller destinations with explicit target modes.
///
/// # Errors
/// Rejects invalid metadata, shapes, modes, overlapping targets, shared or
/// read-only storage, and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{run_into_with_modes, Error, Op}, tensor::Tensor, target::TargetMode};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor, y: &mut Tensor) -> Result<(), Error> {
///     run_into_with_modes(op, e, &[x], std::slice::from_mut(y), &[TargetMode::Overwrite])
/// }
/// ```
pub fn run_into_with_modes(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
    outputs: &mut [Tensor],
    modes: &[TargetMode],
) -> Result<(), Error> {
    if modes.len() != outputs.len() {
        return Err(Error::Shape);
    }
    if modes
        .iter()
        .all(|mode| matches!(mode, TargetMode::Overwrite))
    {
        return run_into(op, engine, inputs, outputs);
    }
    dispatch_outputs(op, engine, inputs, outputs, modes)
}

fn dispatch_outputs(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
    outputs: &mut [Tensor],
    modes: &[TargetMode],
) -> Result<(), Error> {
    match outputs.len() {
        0 => {
            run_entry::<0>(
                op,
                engine,
                Inputs::Borrowed(inputs),
                Some(outputs),
                modes,
                false,
            )?;
        }
        1 => {
            run_entry::<1>(
                op,
                engine,
                Inputs::Borrowed(inputs),
                Some(outputs),
                modes,
                false,
            )?;
        }
        2 => {
            run_entry::<2>(
                op,
                engine,
                Inputs::Borrowed(inputs),
                Some(outputs),
                modes,
                false,
            )?;
        }
        3 => {
            run_entry::<3>(
                op,
                engine,
                Inputs::Borrowed(inputs),
                Some(outputs),
                modes,
                false,
            )?;
        }
        _ => {
            run_entry::<4>(
                op,
                engine,
                Inputs::Borrowed(inputs),
                Some(outputs),
                modes,
                false,
            )?;
        }
    }
    Ok(())
}

/// K3, K3b: checks `dest`, seen through `layout`, for an output `meta`.
fn validate_destination(
    meta: &Meta,
    dest: &Tensor,
    layout: &Layout,
    mode: TargetMode,
) -> Result<(), Error> {
    let dtype = dest.dtype();
    if dtype != meta.dtype {
        return Err(TensorError::DType.into());
    }
    if layout.dims() != meta.dims.as_slice() {
        return Err(Error::Shape);
    }
    if !layout.is_injective() {
        return Err(Error::Layout);
    }
    let span = layout.span().map_err(TensorError::from)?;
    if span.end > dest.storage().len() {
        return Err(Error::Layout);
    }
    if let TargetMode::Combine { alpha, beta } = mode {
        alpha.validate(dtype)?;
        beta.validate(dtype)?;
    }
    Ok(dest.storage().check_writable()?)
}

/// Host bytes that a guard of `tensor` borrows: the enclosing span of its
/// layout, not the whole allocation (K3).
fn byte_span(tensor: &Tensor) -> Result<std::ops::Range<usize>, Error> {
    let span = tensor.layout().span().map_err(TensorError::from)?;
    let base = tensor.storage().base_address();
    let address = |index: usize| {
        index
            .checked_mul(tensor.dtype().size())
            .and_then(|bytes| base.checked_add(bytes))
            .ok_or(Error::Layout)
    };
    Ok(address(span.start)?..address(span.end)?)
}

fn ranges_overlap(a: &std::ops::Range<usize>, b: &std::ops::Range<usize>) -> bool {
    !a.is_empty() && !b.is_empty() && a.start < b.end && b.start < a.end
}

fn validate_overlaps<'a>(
    inputs: impl IntoIterator<Item = &'a Tensor>,
    destinations: &[&Tensor],
) -> Result<(), Error> {
    let mut spans = InlineVec::<(std::ops::Range<usize>, bool), 8>::new();
    for input in inputs {
        spans.push((byte_span(input)?, false));
    }
    for dest in destinations {
        spans.push((byte_span(dest)?, true));
    }
    let spans = spans.as_slice();
    for i in 0..spans.len() {
        for j in (i + 1)..spans.len() {
            let (span_a, dest_a) = &spans[i];
            let (span_b, dest_b) = &spans[j];
            if (*dest_a || *dest_b) && ranges_overlap(span_a, span_b) {
                return Err(Error::Overlap);
            }
        }
    }
    Ok(())
}

fn donation_candidate(
    op: &impl Op,
    owned: &[Tensor],
    meta: &Meta,
    target_meta: &TargetMeta,
) -> Result<Option<usize>, Error> {
    for alias in op.aliases() {
        if alias.output != 0 {
            continue;
        }
        let Some(input) = owned.get(alias.input) else {
            continue;
        };
        // S2: only writable native storage that this handle owns exclusively
        // may be donated. Adopted foreign storage stays with its owner.
        if !input.storage().is_native() || !alias.kind.admits(input.layout(), &target_meta.layout) {
            continue;
        }
        if validate_destination(meta, input, &target_meta.layout, target_meta.mode).is_err() {
            continue;
        }
        let target_span = byte_span(input)?;
        let mut overlap = false;
        for (index, other) in owned.iter().enumerate() {
            if index == alias.input {
                continue;
            }
            if ranges_overlap(&target_span, &byte_span(other)?) {
                overlap = true;
                break;
            }
        }
        if !overlap {
            return Ok(Some(alias.input));
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn run_entry<const N: usize>(
    op: &impl Op,
    engine: &mut Engine,
    inputs: Inputs<'_>,
    mut outputs: Option<&mut [Tensor]>,
    modes: &[TargetMode],
    single: bool,
) -> Result<InlineVec<Tensor, N>, Error> {
    let single_read;
    let (borrowed_inputs, mut owned_inputs, conj) = match inputs {
        Inputs::Borrowed(slice) => (Some(slice), None, false),
        Inputs::Owned(slice) => (None, Some(slice), false),
        Inputs::Conjugated(view) => {
            single_read = [view];
            (Some(single_read.as_slice()), None, true)
        }
        Inputs::ConjugatedOwned(input) => (None, Some(vec![input]), true),
    };
    if let Some(cause) = &engine.broken {
        return Err(Error::EngineBroken(cause.clone()));
    }

    let mut input_metas = InlineVec::<Meta, 4>::new();
    if let Some(slice) = borrowed_inputs {
        for input in slice {
            input.map()?;
            input_metas.push(Meta {
                dtype: input.dtype(),
                dims: Dims::new(input.layout().dims()),
            });
        }
    } else if let Some(slice) = owned_inputs.as_deref() {
        for input in slice {
            input.map()?;
            input_metas.push(Meta {
                dtype: input.dtype(),
                dims: Dims::new(input.layout().dims()),
            });
        }
    }

    let mut shapes = Shapes::new();
    let mut metas = Metas::new();
    op.infer(&mut shapes, input_metas.as_slice(), &mut metas)?;
    if single && metas.len() != 1 {
        return Err(Error::Shape);
    }

    let count = metas.len();
    let mut target_metas = InlineVec::<TargetMeta, N>::new();
    let mut compact_lens = InlineVec::<usize, N>::new();
    match &outputs {
        None => {
            for index in 0..count {
                let meta = &metas[index];
                let (layout, len) =
                    Layout::compact_counted(meta.dims.as_slice()).map_err(TensorError::from)?;
                target_metas.push(TargetMeta {
                    dtype: meta.dtype,
                    layout,
                    mode: TargetMode::Overwrite,
                });
                compact_lens.push(len);
            }
        }
        Some(destinations) => {
            if destinations.len() != count || modes.len() != count {
                return Err(Error::Shape);
            }
            for index in 0..count {
                let meta = &metas[index];
                let dest = &destinations[index];
                let mode = modes[index];
                validate_destination(meta, dest, dest.layout(), mode)?;
                target_metas.push(TargetMeta {
                    dtype: meta.dtype,
                    layout: dest.layout().clone(),
                    mode,
                });
                compact_lens.push(0);
            }
            let mut refs = InlineVec::<&Tensor, 4>::new();
            for dest in destinations.iter() {
                refs.push(dest);
            }
            if let Some(slice) = borrowed_inputs {
                validate_overlaps(slice.iter().copied(), refs.as_slice())?;
            } else if let Some(slice) = owned_inputs.as_deref() {
                validate_overlaps(slice.iter(), refs.as_slice())?;
            }
        }
    }

    let support = op.support(
        &engine.engine_target(),
        input_metas.as_slice(),
        target_metas.as_slice(),
    );
    if matches!(support, Support::Unsupported) {
        return Err(Error::Unsupported);
    }

    let mut donated_block: Option<HostBlock> = None;
    let mut donor = None;
    if outputs.is_none() && count == 1 {
        if let Some(owned) = owned_inputs.as_mut() {
            if let Some(index) = donation_candidate(op, owned, &metas[0], &target_metas[0])? {
                let (block, _, _) = owned.remove(index).into_parts();
                donated_block = Some(block);
                donor = Some(index);
            }
        }
    }

    let pool = engine.pool.clone();
    let mut records = InlineVec::<TargetRecord, N>::new();
    let outputs_present = outputs.is_some();
    for (index, target_meta) in target_metas.into_iter().enumerate() {
        let meta = &metas[index];
        let layout = target_meta.layout;
        let state = match (outputs_present, target_meta.mode, support) {
            (false, _, _) => TargetState::Fresh,
            (true, TargetMode::Overwrite, Support::Native) => TargetState::Overwrite,
            (true, TargetMode::Overwrite, Support::WithTemporary) => TargetState::StagedOverwrite,
            (true, TargetMode::Combine { alpha, beta }, Support::Native) => {
                TargetState::NativeCombine { alpha, beta }
            }
            (true, TargetMode::Combine { alpha, beta }, Support::WithTemporary) => {
                TargetState::Combine { alpha, beta }
            }
            (_, _, Support::Unsupported) => unreachable!("checked above"),
        };
        if index == 0 {
            if let Some(block) = donated_block.take() {
                records.push(TargetRecord::donated(meta.dtype, layout, block));
                continue;
            }
        }
        match state {
            TargetState::Fresh => {
                let len = compact_lens[index];
                records.push(TargetRecord::fresh_compact(
                    meta.dtype,
                    layout,
                    len,
                    pool.clone(),
                )?);
            }
            TargetState::Overwrite | TargetState::NativeCombine { .. } => {
                records.push(TargetRecord::caller(
                    meta.dtype,
                    layout,
                    state,
                    pool.clone(),
                ));
            }
            TargetState::StagedOverwrite | TargetState::Combine { .. } => {
                let (compact, len) =
                    Layout::compact_counted(meta.dims.as_slice()).map_err(TensorError::from)?;
                compact_lens.as_mut_slice()[index] = len;
                records.push(TargetRecord::fresh_with_state(
                    meta.dtype,
                    compact,
                    len,
                    state,
                    pool.clone(),
                )?);
            }
        }
    }

    let mut targets = InlineVec::<Target<'_>, 4>::new();
    match outputs.as_deref_mut() {
        None => {
            for record in records.iter_mut() {
                targets.push(Target::fresh(record));
            }
        }
        Some(destinations) => {
            let mut dest_iter = destinations.iter_mut();
            for (index, record) in records.iter_mut().enumerate() {
                let dest = dest_iter.next().ok_or(Error::Shape)?;
                match (modes[index], support) {
                    (_, Support::Native) => targets.push(Target::overwrite(record, dest)),
                    _ => targets.push(Target::fresh(record)),
                }
            }
        }
    }

    let mut input_refs = InlineVec::<Operand<'_>, 4>::new();
    if let Some(slice) = borrowed_inputs {
        for view in slice {
            input_refs.push(Operand::Read { view, conj });
        }
    } else if let Some(slice) = owned_inputs.as_deref() {
        let mut remaining = slice.iter();
        for index in 0..input_metas.as_slice().len() {
            input_refs.push(if donor == Some(index) {
                Operand::InTarget { output: 0, conj }
            } else {
                Operand::Read {
                    view: remaining.next().ok_or(Error::Shape)?,
                    conj,
                }
            });
        }
    }

    let call = Call {
        op: identity(op),
        engine,
        inputs: input_refs.as_slice(),
        targets: Targets(targets),
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| op.run(call)));
    match outcome {
        Ok(result) => result?,
        Err(payload) => {
            let cause = panic_cause(payload.as_ref());
            engine.broken = Some(cause.clone());
            return Err(Error::EngineBroken(cause));
        }
    }
    for record in records.as_slice() {
        if !record.written {
            return Err(Error::Unwritten);
        }
    }

    let mut results = InlineVec::<Tensor, N>::new();
    for (index, record) in records.into_iter().enumerate() {
        match record.state {
            TargetState::Fresh => {
                let block = record.block.ok_or(Error::Unwritten)?;
                results.push(Tensor::from_block(record.layout, record.dtype, block));
            }
            TargetState::Overwrite | TargetState::NativeCombine { .. } => {}
            TargetState::StagedOverwrite => {
                let block = record.block.ok_or(Error::Unwritten)?;
                let temp = Tensor::from_block(record.layout, record.dtype, block);
                let dest = outputs
                    .as_deref_mut()
                    .and_then(|outputs| outputs.get_mut(index))
                    .ok_or(Error::Shape)?;
                copy_into(dest, &temp)?;
            }
            TargetState::Combine { alpha, beta } => {
                let block = record.block.ok_or(Error::Unwritten)?;
                let temp = Tensor::from_block(record.layout, record.dtype, block);
                let dest = outputs
                    .as_deref_mut()
                    .and_then(|outputs| outputs.get_mut(index))
                    .ok_or(Error::Shape)?;
                combine_into(dest, &temp, alpha, beta)?;
            }
        }
    }
    Ok(results)
}

fn panic_cause(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("non-string kernel panic")
        .to_owned()
}

fn copy_into(dest: &mut Tensor, temp: &Tensor) -> Result<(), Error> {
    let layout = dest.layout().clone();
    let count = layout.element_count().expect("validated layout");
    match dest.dtype() {
        DType::F32 => copy_typed::<f32>(dest, temp, &layout, count),
        DType::F64 => copy_typed::<f64>(dest, temp, &layout, count),
        DType::I32 => copy_typed::<i32>(dest, temp, &layout, count),
        DType::I64 => copy_typed::<i64>(dest, temp, &layout, count),
        DType::Bool => copy_typed::<bool>(dest, temp, &layout, count),
        DType::C32 => copy_typed::<num_complex::Complex32>(dest, temp, &layout, count),
        DType::C64 => copy_typed::<num_complex::Complex64>(dest, temp, &layout, count),
    }
}

fn copy_typed<T: Element>(
    dest: &mut Tensor,
    temp: &Tensor,
    dest_layout: &Layout,
    count: usize,
) -> Result<(), Error> {
    let start = dest_layout.span().map_err(TensorError::from)?.start;
    let dest_slice = dest.initialised_span_mut::<T>()?;
    let guard = temp.map()?;
    let view = guard.host::<T>()?;
    let temp_data = view.data();
    let temp_layout = temp.layout().clone();
    for linear in 0..count {
        let d = dest_layout.offset_at(linear).map_err(TensorError::from)? as usize - start;
        let s = temp_layout.offset_at(linear).map_err(TensorError::from)? as usize;
        dest_slice[d] = temp_data[s];
    }
    Ok(())
}

fn combine_into(dest: &mut Tensor, temp: &Tensor, alpha: Coeff, beta: Coeff) -> Result<(), Error> {
    let layout = dest.layout().clone();
    let count = layout.element_count().expect("validated layout");
    match dest.dtype() {
        DType::F32 => {
            combine_typed::<f32>(dest, temp, &layout, count, alpha.re as f32, beta.re as f32)
        }
        DType::F64 => combine_typed::<f64>(dest, temp, &layout, count, alpha.re, beta.re),
        DType::C32 => combine_typed::<num_complex::Complex32>(
            dest,
            temp,
            &layout,
            count,
            num_complex::Complex32 {
                re: alpha.re as f32,
                im: alpha.im as f32,
            },
            num_complex::Complex32 {
                re: beta.re as f32,
                im: beta.im as f32,
            },
        ),
        DType::C64 => combine_typed::<num_complex::Complex64>(
            dest,
            temp,
            &layout,
            count,
            num_complex::Complex64 {
                re: alpha.re,
                im: alpha.im,
            },
            num_complex::Complex64 {
                re: beta.re,
                im: beta.im,
            },
        ),
        _ => Err(Error::Unsupported),
    }
}

trait CombineElement: Element {
    fn scale(new: Self, alpha: Self) -> Self;
    fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self;
    fn is_zero(self) -> bool;
}

macro_rules! real_combine {
    ($($t:ty),*) => {$(
        impl CombineElement for $t {
            fn scale(new: Self, alpha: Self) -> Self { alpha * new }
            fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self {
                alpha * new + beta * old
            }
            fn is_zero(self) -> bool { self == 0.0 }
        }
    )*};
}
real_combine!(f32, f64);

macro_rules! complex_combine {
    ($($t:ty),*) => {$(
        impl CombineElement for $t {
            fn scale(new: Self, alpha: Self) -> Self { alpha * new }
            fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self {
                alpha * new + beta * old
            }
            fn is_zero(self) -> bool { self.re == 0.0 && self.im == 0.0 }
        }
    )*};
}
complex_combine!(num_complex::Complex32, num_complex::Complex64);

fn combine_typed<T: CombineElement>(
    dest: &mut Tensor,
    temp: &Tensor,
    dest_layout: &Layout,
    count: usize,
    alpha: T,
    beta: T,
) -> Result<(), Error> {
    let start = dest_layout.span().map_err(TensorError::from)?.start;
    let dest_slice = dest.initialised_span_mut::<T>()?;
    let guard = temp.map()?;
    let view = guard.host::<T>()?;
    let temp_data = view.data();
    let temp_layout = temp.layout().clone();
    let beta_zero = beta.is_zero();
    for linear in 0..count {
        let d = dest_layout.offset_at(linear).map_err(TensorError::from)? as usize - start;
        let s = temp_layout.offset_at(linear).map_err(TensorError::from)? as usize;
        let new = temp_data[s];
        dest_slice[d] = if beta_zero {
            T::scale(new, alpha)
        } else {
            T::combine(new, dest_slice[d], alpha, beta)
        };
    }
    Ok(())
}

// InlineVec is a slice-like container; IntoIterator is provided through
// `into_iter` without requiring a public trait implementation.
impl<'a, T, const N: usize> IntoIterator for &'a InlineVec<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a mut InlineVec<T, N> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_kinds_check_storage_order_and_element_count() {
        let compact = |dims: &[usize]| Layout::compact(dims).unwrap();
        let relabel = AliasKind::CompactRelabel;
        assert!(relabel.admits(&compact(&[2, 3]), &compact(&[6])));
        assert!(relabel.admits(&compact(&[6]), &compact(&[3, 2])));
        assert!(!relabel.admits(&compact(&[2, 3]), &compact(&[5])));
        // Equal dims, but the elements are stored in the other order.
        let permuted = compact(&[2, 3]).transpose(&[1, 0]).unwrap();
        assert_eq!(permuted.dims(), compact(&[3, 2]).dims());
        assert!(!relabel.admits(&permuted, &compact(&[3, 2])));
        assert!(!relabel.admits(&Layout::new(&[6], &[1], 1).unwrap(), &compact(&[6])));
        assert!(!AliasKind::SameLayout.admits(&compact(&[2, 3]), &compact(&[6])));
        assert!(AliasKind::SameLayout.admits(&compact(&[2, 3]), &compact(&[2, 3])));
    }
}
