//! Shape inference shared by concrete and symbolic shapes (O2, O3).

use std::{
    fmt,
    ops::{Deref, DerefMut},
    ptr,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

use crate::{error::Error, inline::InlineVec, layout::Layout, tensor::DType};

/// A checked concrete extent, or a handle to an expression in [`Shapes`].
///
/// # Examples
///
/// ```
/// use tenferro_core::op::{Dim, Shapes};
/// let mut shapes = Shapes::new();
/// assert_eq!(Dim::new(4).concrete(), Some(4));
/// assert_eq!(shapes.symbolic()?.concrete(), None);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
// One word, so that inline dims stay small. The top bit marks a handle:
// 31 bits of owner, then 32 bits of expression index. Owner 0 is never used.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Dim(u64);

const SYMBOLIC: u64 = 1 << 63;
const LAST_OWNER: u32 = (1 << 31) - 1;

enum DimKind {
    Concrete(usize),
    Symbolic { owner: u32, id: u32 },
}

impl Dim {
    /// A concrete extent. An extent above `isize::MAX` cannot describe memory;
    /// it becomes a handle without owner, which every use rejects.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// let huge = Dim::new(usize::MAX);
    /// assert!(Shapes::new().add(huge, Dim::new(1)).is_err());
    /// ```
    #[inline]
    pub const fn new(extent: usize) -> Self {
        let extent = extent as u64;
        Self(if extent > isize::MAX as u64 {
            SYMBOLIC
        } else {
            extent
        })
    }

    /// The extent, unless this is a symbolic handle.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::op::Dim::new(3).concrete(), Some(3));
    /// ```
    #[inline]
    pub const fn concrete(self) -> Option<usize> {
        if self.0 & SYMBOLIC == 0 {
            Some(self.0 as usize)
        } else {
            None
        }
    }

    /// The extents of a layout, which fit in `isize`: each one is its own
    /// concrete `Dim`.
    #[inline]
    fn of_extents(extents: &[usize; 8]) -> [Self; 8] {
        if size_of::<usize>() == size_of::<Self>() {
            // One block copy. Word by word, the next copy of these extents
            // would wait until all words have left the store buffer.
            // SAFETY: `Dim` is a transparent `u64`, which has the size of
            // `usize` here, and every bit pattern is a valid `Dim`.
            unsafe { ptr::from_ref(extents).cast::<[Self; 8]>().read_unaligned() }
        } else {
            extents.map(|extent| Self(extent as u64))
        }
    }

    #[inline]
    fn kind(self) -> DimKind {
        match self.concrete() {
            Some(extent) => DimKind::Concrete(extent),
            None => DimKind::Symbolic {
                owner: (self.0 >> 32) as u32 & LAST_OWNER,
                id: self.0 as u32,
            },
        }
    }
}

impl fmt::Debug for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind() {
            DimKind::Concrete(extent) => write!(f, "{extent}"),
            DimKind::Symbolic { owner, id } => write!(f, "s{owner}.{id}"),
        }
    }
}

/// Dimensions of a shape, inline for up to eight axes.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::{Dim, Dims};
/// assert_eq!(*Dims::new(&[2, 3]), [Dim::new(2), Dim::new(3)]);
/// ```
#[derive(Clone)]
pub struct Dims {
    rank: usize,
    /// Up to 8 extents; unused entries are zero.
    inline: [Dim; 8],
    /// All extents beyond 8 axes.
    spill: Option<Arc<[Dim]>>,
}

impl Dims {
    /// Concrete dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::op::Dims::new(&[4]).len(), 1);
    /// ```
    #[inline]
    pub fn new(extents: &[usize]) -> Self {
        Self::build(extents, |&extent| Dim::new(extent))
    }

    #[inline]
    fn build<T>(values: &[T], dim: impl Fn(&T) -> Dim) -> Self {
        if values.len() > 8 {
            return Self {
                rank: values.len(),
                inline: [Dim(0); 8],
                spill: Some(values.iter().map(dim).collect()),
            };
        }
        let mut inline = [Dim(0); 8];
        for (slot, value) in inline.iter_mut().zip(values) {
            *slot = dim(value);
        }
        Self {
            rank: values.len(),
            inline,
            spill: None,
        }
    }

    /// The dimensions of a layout.
    #[inline]
    pub(crate) fn of(layout: &Layout) -> Self {
        #[cold]
        fn spilled(dims: &[usize]) -> Arc<[Dim]> {
            dims.iter().map(|&extent| Dim::new(extent)).collect()
        }
        // One construction for both cases: with two, the compiler merges them
        // word by word.
        let (rank, inline) = layout.inline_dims();
        Self {
            rank,
            inline: Dim::of_extents(inline),
            spill: (rank > 8).then(|| spilled(layout.dims())),
        }
    }

    /// Whether these are exactly the concrete extents `extents`.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_core::op::Dims::new(&[4, 2]).is(&[4, 2]));
    /// ```
    #[inline]
    pub fn is(&self, extents: &[usize]) -> bool {
        self.len() == extents.len()
            && self
                .iter()
                .zip(extents)
                .all(|(dim, &extent)| dim.concrete() == Some(extent))
    }
}

impl From<&[Dim]> for Dims {
    #[inline]
    fn from(dims: &[Dim]) -> Self {
        Self::build(dims, |&dim| dim)
    }
}

impl Deref for Dims {
    type Target = [Dim];

    #[inline]
    fn deref(&self) -> &[Dim] {
        if self.rank <= 8 {
            return &self.inline[..self.rank];
        }
        self.spill.as_deref().unwrap_or_default()
    }
}

impl DerefMut for Dims {
    fn deref_mut(&mut self) -> &mut [Dim] {
        match &mut self.spill {
            None => &mut self.inline[..self.rank.min(8)],
            Some(dims) => Arc::make_mut(dims),
        }
    }
}

impl PartialEq for Dims {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl Eq for Dims {}

impl fmt::Debug for Dims {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

/// When the extents of an output are known (O3).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::{Dims, Extent, Meta}, tensor::DType};
/// assert_eq!(Meta::new(DType::F64, Dims::new(&[2])).extent, Extent::Exact);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Extent {
    /// `dims` are the output's extents.
    Exact,
    /// `dims` are a capacity. The kernel publishes extents within it.
    Bounded,
    /// The kernel allocates once it knows the extents. An axis that is known
    /// before is concrete in `dims`, every other axis is a symbolic handle.
    Deferred,
}

/// Dtype and shape of one operand or output.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::{Dims, Meta}, tensor::DType};
/// let meta = Meta::new(DType::F64, Dims::new(&[2, 3]));
/// assert!(meta.dims.is(&[2, 3]));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    /// Element type.
    pub dtype: DType,
    /// Dimensions, read as `extent` says.
    pub dims: Dims,
    /// When the dimensions are known. Operands are always exact.
    pub extent: Extent,
}

impl Meta {
    /// Describes an exact shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::{Dims, Meta}, tensor::DType};
    /// assert_eq!(Meta::new(DType::I32, Dims::new(&[])).dims.len(), 0);
    /// ```
    #[inline]
    pub fn new(dtype: DType, dims: Dims) -> Self {
        Self {
            dtype,
            dims,
            extent: Extent::Exact,
        }
    }

    /// Reads the dimensions as `extent` says.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::{Dims, Extent, Meta}, tensor::DType};
    /// let meta = Meta::new(DType::I64, Dims::new(&[8])).with_extent(Extent::Bounded);
    /// assert_eq!(meta.extent, Extent::Bounded);
    /// ```
    #[must_use = "use the returned metadata: `let meta = meta.with_extent(extent);`"]
    pub fn with_extent(mut self, extent: Extent) -> Self {
        self.extent = extent;
        self
    }
}

/// Entry-owned storage that `infer` writes output metadata into (O1).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::{Dims, Meta, Metas}, tensor::DType};
/// let mut metas = Metas::new();
/// metas.push(Meta::new(DType::F64, Dims::new(&[1])));
/// assert_eq!(metas.len(), 1);
/// ```
pub struct Metas(InlineVec<Meta, 4>);

impl Metas {
    /// Creates empty storage.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_core::op::Metas::new().is_empty());
    /// ```
    #[inline]
    pub fn new() -> Self {
        Self(InlineVec::new())
    }

    /// Appends the metadata of the next output.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::{Dims, Meta, Metas}, tensor::DType};
    /// Metas::new().push(Meta::new(DType::F64, Dims::new(&[1])));
    /// ```
    #[inline]
    pub fn push(&mut self, meta: Meta) {
        self.0.push(meta);
    }

    /// Appends an exact output with the dtype and the extents of an operand,
    /// for ops that keep the shape. It is `push(like.clone())` without the
    /// intermediate copy.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::{Dims, Meta, Metas}, tensor::DType};
    /// let x = Meta::new(DType::F64, Dims::new(&[2, 3]));
    /// let mut y = Metas::new();
    /// y.push_like(&x);
    /// assert_eq!(y[0], x);
    /// ```
    #[inline]
    pub fn push_like(&mut self, like: &Meta) {
        self.0
            .push_with(|| Meta::new(like.dtype, like.dims.clone()));
    }
}

impl Default for Metas {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for Metas {
    type Target = [Meta];

    #[inline]
    fn deref(&self) -> &[Meta] {
        &self.0
    }
}

impl DerefMut for Metas {
    fn deref_mut(&mut self) -> &mut [Meta] {
        &mut self.0
    }
}

impl fmt::Debug for Metas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

/// Guard kind recorded by [`Shapes::same`] and [`Shapes::at_least`].
///
/// # Examples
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

impl GuardKind {
    fn holds(self, left: usize, right: usize) -> bool {
        match self {
            Self::Same => left == right,
            Self::AtLeast => left >= right,
        }
    }
}

/// A condition on symbolic extents that inference could not decide.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::{Dim, GuardKind, Shapes};
/// let mut shapes = Shapes::new();
/// let n = shapes.symbolic()?;
/// shapes.at_least(n, Dim::new(1))?;
/// assert_eq!(shapes.guards()[0].kind, GuardKind::AtLeast);
/// # Ok::<(), tenferro_core::op::Error>(())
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

impl DimOp {
    /// The checked result; `None` on overflow, underflow or division by zero.
    fn eval(self, a: usize, b: usize) -> Option<usize> {
        let value = match self {
            Self::Add => a.checked_add(b),
            Self::Sub => a.checked_sub(b),
            Self::Mul => a.checked_mul(b),
            Self::FloorDiv => a.checked_div(b),
            Self::Min => Some(a.min(b)),
            Self::Max => Some(a.max(b)),
        }?;
        (value <= isize::MAX as usize).then_some(value)
    }
}

#[derive(Debug)]
enum ShapeExpr {
    Input(usize),
    Binary { op: DimOp, left: Dim, right: Dim },
}

/// Shape arithmetic for [`infer`](crate::op::Op::infer), which is written once
/// for concrete and symbolic shapes (O2).
///
/// Concrete extents are computed at once and allocate nothing. Symbolic ones
/// record an expression, and conditions on them become guards; both are
/// evaluated by [`bind`](Self::bind).
///
/// # Examples
///
/// ```
/// use tenferro_core::op::{Dim, Shapes};
/// let mut shapes = Shapes::new();
/// let n = shapes.symbolic()?;
/// let twice = shapes.mul(n, Dim::new(2))?;
/// assert_eq!(shapes.bind(&[3])?.extent(twice)?, 6);
/// assert_eq!(shapes.mul(Dim::new(3), Dim::new(2))?, Dim::new(6));
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Default)]
pub struct Shapes {
    /// Zero until the first symbolic extent; concrete inference stays free of
    /// shared state.
    owner: u32,
    inputs: usize,
    exprs: Vec<ShapeExpr>,
    guards: Vec<ShapeGuard>,
}

static NEXT_OWNER: AtomicU32 = AtomicU32::new(1);

impl Shapes {
    /// Creates an empty context.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_core::op::Shapes::new().guards().is_empty());
    /// ```
    #[inline]
    pub const fn new() -> Self {
        Self {
            owner: 0,
            inputs: 0,
            exprs: Vec::new(),
            guards: Vec::new(),
        }
    }

    /// Creates the next symbolic input extent.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] when no more handles can be made.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut shapes = tenferro_core::op::Shapes::new();
    /// assert!(shapes.symbolic()?.concrete().is_none());
    /// # Ok::<(), tenferro_core::op::Error>(())
    /// ```
    pub fn symbolic(&mut self) -> Result<Dim, Error> {
        let dim = self.record(ShapeExpr::Input(self.inputs))?;
        self.inputs += 1;
        Ok(dim)
    }

    fn record(&mut self, expr: ShapeExpr) -> Result<Dim, Error> {
        if self.owner == 0 {
            self.owner = NEXT_OWNER
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |owner| {
                    (owner <= LAST_OWNER).then_some(owner + 1)
                })
                .map_err(|_| Error::Shape)?;
        }
        let id = u32::try_from(self.exprs.len()).map_err(|_| Error::Shape)?;
        self.exprs.push(expr);
        Ok(Dim(SYMBOLIC | u64::from(self.owner) << 32 | u64::from(id)))
    }

    /// The guards recorded so far.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::op::Shapes::new().guards().len(), 0);
    /// ```
    pub fn guards(&self) -> &[ShapeGuard] {
        &self.guards
    }

    /// The concrete extent, or `None` for a handle of this context.
    #[inline]
    fn check(&self, dim: Dim) -> Result<Option<usize>, Error> {
        match dim.kind() {
            DimKind::Concrete(extent) => Ok(Some(extent)),
            DimKind::Symbolic { owner, id }
                if owner == self.owner && owner != 0 && (id as usize) < self.exprs.len() =>
            {
                Ok(None)
            }
            DimKind::Symbolic { .. } => Err(Error::Shape),
        }
    }

    #[inline]
    fn binary(&mut self, op: DimOp, left: Dim, right: Dim) -> Result<Dim, Error> {
        match (self.check(left)?, self.check(right)?) {
            (Some(a), Some(b)) => op.eval(a, b).map(Dim::new).ok_or(Error::Shape),
            (_, Some(0)) if matches!(op, DimOp::FloorDiv) => Err(Error::Shape),
            _ => self.record(ShapeExpr::Binary { op, left, right }),
        }
    }

    /// `left + right`.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on overflow or for a foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert_eq!(Shapes::new().add(Dim::new(2), Dim::new(3)).unwrap(), Dim::new(5));
    /// ```
    pub fn add(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Add, left, right)
    }

    /// `left - right`.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on underflow or for a foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert!(Shapes::new().sub(Dim::new(2), Dim::new(3)).is_err());
    /// ```
    pub fn sub(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Sub, left, right)
    }

    /// `left * right`.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on overflow or for a foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert_eq!(Shapes::new().mul(Dim::new(4), Dim::new(3)).unwrap(), Dim::new(12));
    /// ```
    pub fn mul(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Mul, left, right)
    }

    /// `left / right`, rounded down.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on division by zero or for a foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert_eq!(Shapes::new().floor_div(Dim::new(7), Dim::new(3)).unwrap(), Dim::new(2));
    /// ```
    pub fn floor_div(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::FloorDiv, left, right)
    }

    /// The smaller extent.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] for a foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert_eq!(Shapes::new().min(Dim::new(2), Dim::new(3)).unwrap(), Dim::new(2));
    /// ```
    pub fn min(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Min, left, right)
    }

    /// The larger extent.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] for a foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert_eq!(Shapes::new().max(Dim::new(2), Dim::new(3)).unwrap(), Dim::new(3));
    /// ```
    pub fn max(&mut self, left: Dim, right: Dim) -> Result<Dim, Error> {
        self.binary(DimOp::Max, left, right)
    }

    /// The number of elements of a shape.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] on overflow or for a foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Dims, Shapes};
    /// assert_eq!(Shapes::new().product(&Dims::new(&[2, 3])).unwrap(), Dim::new(6));
    /// ```
    pub fn product(&mut self, dims: &[Dim]) -> Result<Dim, Error> {
        dims.iter()
            .try_fold(Dim::new(1), |count, &dim| self.mul(count, dim))
    }

    #[inline]
    fn guard(&mut self, kind: GuardKind, left: Dim, right: Dim) -> Result<(), Error> {
        if let (Some(a), Some(b)) = (self.check(left)?, self.check(right)?) {
            return if kind.holds(a, b) {
                Ok(())
            } else {
                Err(Error::Shape)
            };
        }
        self.guards.push(ShapeGuard { kind, left, right });
        Ok(())
    }

    /// Requires equal extents.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] for different concrete extents or a foreign
    /// handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert!(Shapes::new().same(Dim::new(2), Dim::new(3)).is_err());
    /// ```
    pub fn same(&mut self, left: Dim, right: Dim) -> Result<(), Error> {
        self.guard(GuardKind::Same, left, right)
    }

    /// Requires `left >= right`.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] if concrete extents violate it, or for a
    /// foreign handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert!(Shapes::new().at_least(Dim::new(3), Dim::new(2)).is_ok());
    /// ```
    #[inline]
    pub fn at_least(&mut self, left: Dim, right: Dim) -> Result<(), Error> {
        self.guard(GuardKind::AtLeast, left, right)
    }

    /// Evaluates every expression for concrete inputs, given in the order in
    /// which [`symbolic`](Self::symbolic) created them, and checks the guards.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] for a wrong number of inputs or when a guard
    /// fails or cannot be evaluated.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// let mut shapes = Shapes::new();
    /// let n = shapes.symbolic()?;
    /// shapes.at_least(n, Dim::new(1))?;
    /// assert!(shapes.bind(&[0]).is_err());
    /// assert!(shapes.bind(&[5]).is_ok());
    /// # Ok::<(), tenferro_core::op::Error>(())
    /// ```
    pub fn bind(&self, inputs: &[usize]) -> Result<Bindings, Error> {
        if inputs.len() != self.inputs {
            return Err(Error::Shape);
        }
        let input = |expr: &ShapeExpr| match *expr {
            ShapeExpr::Input(index) => Dim::new(inputs[index]).concrete(),
            ShapeExpr::Binary { .. } => None,
        };
        self.evaluate(self.exprs.iter().map(input).collect())
    }

    /// O3: checks the extents that a kernel found, given with the dims that
    /// `infer` declared for them, against each other and against the guards.
    ///
    /// A guard that these extents do not determine fails: nothing else will
    /// ever decide it.
    pub(crate) fn check_actual(
        &self,
        found: impl Iterator<Item = (Dim, usize)>,
    ) -> Result<(), Error> {
        let mut extents = vec![None; self.exprs.len()];
        for (dim, actual) in found {
            let declared = match (self.check(dim)?, dim.kind()) {
                (None, DimKind::Symbolic { id, .. }) => extents[id as usize].replace(actual),
                (concrete, _) => concrete,
            };
            if declared.is_some_and(|declared| declared != actual) {
                return Err(Error::Shape);
            }
        }
        self.evaluate(extents).map(|_| ())
    }

    /// Completes the known `extents`, one slot per expression, and checks the
    /// guards. A known extent that contradicts its expression is an error.
    fn evaluate(&self, extents: Vec<Option<usize>>) -> Result<Bindings, Error> {
        let mut bound = Bindings {
            owner: self.owner,
            extents,
        };
        for (index, expr) in self.exprs.iter().enumerate() {
            // An operand was recorded before its expression. A failed operand
            // fails the expressions that use it, and no others.
            let ShapeExpr::Binary { op, left, right } = *expr else {
                continue;
            };
            if let (Ok(a), Ok(b)) = (bound.extent(left), bound.extent(right)) {
                let value = op.eval(a, b);
                let known = std::mem::replace(&mut bound.extents[index], value);
                if known.is_some() && known != value {
                    return Err(Error::Shape);
                }
            }
        }
        for guard in &self.guards {
            if !guard
                .kind
                .holds(bound.extent(guard.left)?, bound.extent(guard.right)?)
            {
                return Err(Error::Shape);
            }
        }
        Ok(bound)
    }
}

/// Concrete values of the symbolic extents of one [`Shapes`].
///
/// # Examples
///
/// ```
/// let mut shapes = tenferro_core::op::Shapes::new();
/// let n = shapes.symbolic()?;
/// assert_eq!(shapes.bind(&[7])?.extent(n)?, 7);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Bindings {
    owner: u32,
    extents: Vec<Option<usize>>,
}

impl Bindings {
    /// The value of an extent.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] for a foreign handle or an expression that
    /// overflowed, underflowed or divided by zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Dim, Shapes};
    /// assert_eq!(Shapes::new().bind(&[])?.extent(Dim::new(2))?, 2);
    /// # Ok::<(), tenferro_core::op::Error>(())
    /// ```
    pub fn extent(&self, dim: Dim) -> Result<usize, Error> {
        match dim.kind() {
            DimKind::Concrete(extent) => Some(extent),
            DimKind::Symbolic { owner, id } if owner == self.owner && owner != 0 => {
                self.extents.get(id as usize).copied().flatten()
            }
            DimKind::Symbolic { .. } => None,
        }
        .ok_or(Error::Shape)
    }
}
