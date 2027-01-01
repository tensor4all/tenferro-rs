//! What all kernels share: how the provider reads operands, writes targets, and
//! gets its threads and its memory.

use std::mem::{size_of, MaybeUninit};

use crate::error::failed;
use num_complex::{Complex32, Complex64};
use num_traits::Float;
use strided_view::{RawStridedMut, RawStridedRef};
use tcontract_exec::{BatchPolicy, Exec};
use tenferro_core::{
    engine::{EngineTarget, Execution, Workspace},
    layout::Layout,
    op::{Alias, AliasKind, Call, Dim, Dims, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{FreshGuard, Target, TargetMeta, TargetMode, WriteGuard},
    tensor::{DType, Element, HostGuard, TensorError, View},
};
use tenferro_cpu::one_route::CpuExt;
use tinyvec::TinyVec;

/// Extents or axes without an allocation up to rank 8.
pub(crate) type Axes<T> = TinyVec<[T; 8]>;

/// Alignment of byte scratch, and of each part of it.
const LINE: usize = 64;

/// An element type that the provider and the core both have.
pub(crate) trait Scalar:
    Element
    + cpueinsum::Scalar
    + tlinalg::FaerScalar<Real = Self::RealElement, Complex = Self::ComplexElement>
{
    /// Element type of singular values, eigenvalues and parities.
    type RealElement: Element + Float;
    /// Element type of the eigenvalues and eigenvectors of a general matrix.
    type ComplexElement: Element + tlinalg::FaerScalar<Complex = Self::ComplexElement>;
    fn real(self) -> Self::RealElement;
    fn is_finite(self) -> bool;
    /// `|x|`, without an intermediate that leaves the range of the type.
    fn modulus(self) -> Self::RealElement;
    /// `|x|^2`.
    fn square(self) -> Self::RealElement;
    fn scaled(self, factor: Self::RealElement) -> Self;
    /// The imaginary part, which a real type does not have.
    fn imaginary(self) -> Option<Self::RealElement>;
    /// An element from its parts. A real type ignores `im`.
    fn of_parts(re: Self::RealElement, im: Self::RealElement) -> Self;
    /// The nearest real element.
    fn nearest(value: f64) -> Self::RealElement;
}

macro_rules! scalars {
    ($($t:ty, $real:ty, $complex:ty, |$x:ident| $re:expr, $finite:expr, $modulus:expr, $square:expr,
        $imaginary:expr, |$re_part:ident, $im_part:ident| $parts:expr;)*) => {$(
        impl Scalar for $t {
            type RealElement = $real;
            type ComplexElement = $complex;
            #[inline]
            fn real(self) -> $real {
                let $x = self;
                $re
            }
            #[inline]
            fn is_finite(self) -> bool {
                let $x = self;
                $finite
            }
            #[inline]
            fn modulus(self) -> $real {
                let $x = self;
                $modulus
            }
            #[inline]
            fn square(self) -> $real {
                let $x = self;
                $square
            }
            #[inline]
            fn scaled(self, factor: $real) -> Self {
                self * factor
            }
            #[inline]
            fn imaginary(self) -> Option<$real> {
                let $x = self;
                $imaginary
            }
            #[inline]
            fn of_parts($re_part: $real, $im_part: $real) -> Self {
                $parts
            }
            #[inline]
            fn nearest(value: f64) -> $real {
                value as $real
            }
        }
    )*};
}
scalars! {
    f32, f32, Complex32, |x| x, f32::is_finite(x), x.abs(), x * x, { _ = x; None }, |re, _im| re;
    f64, f64, Complex64, |x| x, f64::is_finite(x), x.abs(), x * x, { _ = x; None }, |re, _im| re;
    Complex32, f32, Complex32, |x| x.re,
        x.re.is_finite() && x.im.is_finite(), x.norm(), x.norm_sqr(),
        Some(x.im), |re, im| Complex32::new(re, im);
    Complex64, f64, Complex64, |x| x.re,
        x.re.is_finite() && x.im.is_finite(), x.norm(), x.norm_sqr(),
        Some(x.im), |re, im| Complex64::new(re, im);
}

/// The host kernel of an op, for one element type.
pub(crate) trait Kernel: Op {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error>;
}

/// Opens the call and runs the kernel for the dtype of the first operand, which
/// all matrices of an op here share.
#[inline]
pub(crate) fn run<K: Kernel>(op: &K, call: Call<'_>) -> Result<(), Error> {
    let (mut e, x, y) = call.open(op)?;
    let dtype = match x.first() {
        Some(Operand::Read { view, .. }) => Some(view.dtype()),
        // The operand became this output, which has the same dtype.
        Some(Operand::InTarget { output, .. }) => y.get(*output).map(Target::dtype),
        None => None,
    };
    match dtype {
        Some(DType::F32) => op.host::<f32>(&mut e, x, y),
        Some(DType::F64) => op.host::<f64>(&mut e, x, y),
        Some(DType::C32) => op.host::<Complex32>(&mut e, x, y),
        Some(DType::C64) => op.host::<Complex64>(&mut e, x, y),
        _ => Err(Error::Unsupported),
    }
}

/// The destinations that every op here takes: an overwrite, staged if one has
/// gaps. The contract gives these ops no combine mode (K4), and the entry
/// refuses a call that asks for one before it writes to any destination.
#[inline]
pub(crate) fn overwrite_only(target: &EngineTarget, y: &[TargetMeta<'_>]) -> Support {
    if !target.is_host() {
        Support::Unsupported
    } else if y.iter().all(TargetMeta::is_compact_overwrite) {
        // First, because it answers for every fresh output.
        Support::Native
    } else if y.iter().any(|y| y.mode != TargetMode::Overwrite) {
        Support::Unsupported
    } else {
        Support::WithTemporary
    }
}

/// The first output may take over the operand `input` (S2).
pub(crate) const fn in_place(input: usize) -> [Alias; 1] {
    [Alias {
        input,
        output: 0,
        kind: AliasKind::SameLayout,
    }]
}

/// The dtype of the magnitudes of `dtype`, for the dtypes this crate supports.
#[inline]
pub(crate) fn real(dtype: DType) -> Result<DType, Error> {
    match dtype {
        DType::F32 | DType::C32 => Ok(DType::F32),
        DType::F64 | DType::C64 => Ok(DType::F64),
        _ => Err(Error::Unsupported),
    }
}

/// The complex dtype with the precision of `dtype`, for the dtypes this crate
/// supports.
#[inline]
pub(crate) fn complex(dtype: DType) -> Result<DType, Error> {
    match dtype {
        DType::F32 | DType::C32 => Ok(DType::C32),
        DType::F64 | DType::C64 => Ok(DType::C64),
        _ => Err(Error::Unsupported),
    }
}

/// Rows and columns of a batch of matrices `[m, n, batch...]`.
#[inline]
pub(crate) fn matrix(x: &Meta) -> Result<(Dim, Dim), Error> {
    real(x.dtype)?;
    match x.dims[..] {
        [m, n, ..] => Ok((m, n)),
        _ => Err(Error::Shape),
    }
}

/// The order of a batch of square matrices.
#[inline]
pub(crate) fn square(cx: &mut Shapes, x: &Meta) -> Result<Dim, Error> {
    let (m, n) = matrix(x)?;
    cx.same(m, n)?;
    Ok(m)
}

/// The shape rule of an op from square matrices to matrices of the same shape.
#[inline]
pub(crate) fn square_like(cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
    let [a] = x else {
        return Err(Error::Shape);
    };
    square(cx, a)?;
    y.push_like(a);
    Ok(())
}

/// Requires equal batch axes, given without the matrix axes.
#[inline]
pub(crate) fn same_batch(cx: &mut Shapes, a: &[Dim], b: &[Dim]) -> Result<(), Error> {
    if a.len() != b.len() {
        return Err(Error::Shape);
    }
    a.iter().zip(b).try_for_each(|(&a, &b)| cx.same(a, b))
}

/// The smaller extent of a matrix. Equal extents need no question to `cx`,
/// which is a call into the core.
#[inline]
pub(crate) fn min_extent(cx: &mut Shapes, m: Dim, n: Dim) -> Result<Dim, Error> {
    if m == n && m.concrete().is_some() {
        return Ok(m);
    }
    cx.min(m, n)
}

/// Adds `[m, n, batch...]` with the batch of the matrices `x`.
///
/// The record is changed where it stays: copying one whose parts were just
/// written costs more than the rest of the shape rule. Extents that `x` has
/// already are not written again.
#[inline]
pub(crate) fn push_matrix(y: &mut Metas, x: &Meta, m: Dim, n: Dim) {
    y.push_like(x);
    if x.dims[..2] != [m, n] {
        if let Some(Meta { dims, .. }) = y.last_mut() {
            dims[..2].copy_from_slice(&[m, n]);
        }
    }
}

/// Adds `[n, batch...]` with the batch of the matrices `x`.
#[inline]
pub(crate) fn push_vector(y: &mut Metas, x: &Meta, n: Dim, dtype: DType) {
    y.push(Meta::new(dtype, Dims::from(&x.dims[1..])));
    if x.dims[1] != n {
        if let Some(Meta { dims, .. }) = y.last_mut() {
            dims[0] = n;
        }
    }
}

/// Adds `[batch...]`, the batch of the matrices `x`.
#[inline]
pub(crate) fn push_scalar(y: &mut Metas, x: &Meta, dtype: DType) {
    y.push(Meta::new(dtype, Dims::from(&x.dims[2..])));
}

/// Calls the provider with the threads of the engine and with its scratch.
#[inline(always)]
pub(crate) fn provide<R>(
    e: &mut Execution<'_>,
    kernel: impl FnOnce(&mut Exec<'_>, Workspace<'_>) -> Result<R, Error>,
) -> Result<R, Error> {
    e.with_exec(|token, work| {
        // Before the token moves: a call between its arguments would make the
        // compiler copy the 200 bytes of the token twice.
        let policy = BatchPolicy::default();
        // No arena: every call of the provider here borrows its workspace.
        let mut exec = Exec::from_token(token, None, policy);
        kernel(&mut exec, work)
    })
}

/// Product of the trailing batch dimensions, avoiding a loop for single
/// matrices (`[]`) and 1D batches (`[b]`).
#[inline]
pub(crate) fn batch_of(dims: &[usize]) -> usize {
    match dims {
        [] => 1,
        [b] => *b,
        rest => rest.iter().product(),
    }
}

/// Returns the view when `x` can be read in place by the provider: a borrowed
/// operand without conjugation and without negative strides.
#[inline]
pub(crate) fn in_place_view<'a>(x: &Operand<'a>) -> Option<View<'a>> {
    let Operand::Read { view, conj: false } = *x else {
        return None;
    };
    if view.layout().strides().iter().any(|&stride| stride < 0) {
        return None;
    }
    Some(view)
}

/// Returns the view when `x` can be read directly as a contiguous column-major
/// slice without copying.
#[inline]
pub(crate) fn contiguous_view<'a>(x: &Operand<'a>) -> Option<View<'a>> {
    let Operand::Read { view, conj: false } = *x else {
        return None;
    };
    if !view.layout().is_contiguous() {
        return None;
    }
    Some(view)
}

/// The error for a scratch size that no allocation can have. It is made only
/// when it is returned: an [`Error`] that is made for `ok_or` is dropped again
/// in every call that succeeds.
#[cold]
fn no_memory() -> Error {
    Error::Tensor(TensorError::HostAllocation)
}

/// Bytes of one part of the scratch for `len` elements.
#[inline]
pub(crate) fn part<T>(len: usize) -> Result<usize, Error> {
    len.checked_mul(size_of::<T>())
        .and_then(|bytes| bytes.checked_next_multiple_of(LINE))
        .ok_or_else(no_memory)
}

/// A part of the scratch, not initialised.
pub(crate) type Bytes<'w> = &'w mut [MaybeUninit<u8>];

/// Error from one provider attempt that may need a larger workspace.
pub(crate) enum AttemptError {
    Provider(tlinalg::Error),
    Other(Error),
}

impl From<tlinalg::Error> for AttemptError {
    #[inline]
    fn from(error: tlinalg::Error) -> Self {
        Self::Provider(error)
    }
}

impl From<Error> for AttemptError {
    #[inline]
    fn from(error: Error) -> Self {
        Self::Other(error)
    }
}

#[inline]
fn split_parts<const N: usize>(
    mut bytes: Bytes<'_>,
    parts: [usize; N],
) -> ([Bytes<'_>; N], Bytes<'_>) {
    let parts = parts.map(|len| {
        let (first, others) = std::mem::take(&mut bytes).split_at_mut(len);
        bytes = others;
        first
    });
    (parts, bytes)
}

/// Runs `attempt` with the engine's kept byte scratch, without querying the
/// provider for its workspace size first. On `InsufficientWorkspace`, grows
/// the byte scratch to the reported size and retries once.
#[inline(always)]
pub(crate) fn run_workspace<R>(
    work: &mut Workspace<'_>,
    exec: &mut Exec<'_>,
    mut attempt: impl FnMut(&mut Exec<'_>, Bytes<'_>) -> tlinalg::Result<R>,
) -> Result<R, Error> {
    let workspace = work.byte_scratch_at_least(0)?;
    match attempt(exec, workspace) {
        Ok(value) => Ok(value),
        Err(tlinalg::Error::InsufficientWorkspace { needed, .. }) => {
            retry_workspace(work, exec, needed, attempt)
        }
        Err(error) => Err(failed(error)),
    }
}

#[cold]
#[inline(never)]
fn retry_workspace<R>(
    work: &mut Workspace<'_>,
    exec: &mut Exec<'_>,
    needed: usize,
    mut attempt: impl FnMut(&mut Exec<'_>, Bytes<'_>) -> tlinalg::Result<R>,
) -> Result<R, Error> {
    let workspace = work.byte_scratch_at_least(needed)?;
    attempt(exec, workspace).map_err(failed)
}

/// Runs `attempt` with `parts` carved from the byte scratch and the remaining
/// kept bytes passed as the provider workspace. On `InsufficientWorkspace`,
/// grows the byte scratch to `sum(parts) + needed` and runs `attempt` again from
/// its beginning.
#[inline]
pub(crate) fn run_with_parts<const N: usize, R>(
    work: &mut Workspace<'_>,
    exec: &mut Exec<'_>,
    parts: [usize; N],
    mut attempt: impl FnMut(&mut Exec<'_>, [Bytes<'_>; N], Bytes<'_>) -> Result<R, AttemptError>,
) -> Result<R, Error> {
    let parts_total = parts
        .iter()
        .try_fold(0_usize, |sum, &bytes| sum.checked_add(bytes))
        .ok_or_else(no_memory)?;
    let bytes = work.byte_scratch_at_least(parts_total)?;
    let (slices, workspace) = split_parts(bytes, parts);
    match attempt(exec, slices, workspace) {
        Ok(value) => Ok(value),
        Err(AttemptError::Provider(tlinalg::Error::InsufficientWorkspace { needed, .. })) => {
            retry_with_parts(work, exec, parts, parts_total, needed, attempt)
        }
        Err(AttemptError::Provider(error)) => Err(failed(error)),
        Err(AttemptError::Other(error)) => Err(error),
    }
}

/// Repeats an attempt that makes one or more calls of the provider. Each of them
/// may ask for more than the one before, so the workspace grows until none does.
#[cold]
#[inline(never)]
fn retry_with_parts<const N: usize, R>(
    work: &mut Workspace<'_>,
    exec: &mut Exec<'_>,
    parts: [usize; N],
    parts_total: usize,
    mut needed: usize,
    mut attempt: impl FnMut(&mut Exec<'_>, [Bytes<'_>; N], Bytes<'_>) -> Result<R, AttemptError>,
) -> Result<R, Error> {
    loop {
        let total = parts_total.checked_add(needed).ok_or_else(no_memory)?;
        let bytes = work.byte_scratch_at_least(total)?;
        let (slices, workspace) = split_parts(bytes, parts);
        match attempt(exec, slices, workspace) {
            Ok(value) => return Ok(value),
            Err(AttemptError::Provider(tlinalg::Error::InsufficientWorkspace {
                needed: more,
                ..
            })) if more > needed => needed = more,
            Err(AttemptError::Provider(error)) => return Err(failed(error)),
            Err(AttemptError::Other(error)) => return Err(error),
        }
    }
}

/// Borrows scratch in parts whose sizes come from [`part`], without a trailing
/// provider workspace.
#[inline]
pub(crate) fn scratch<'w, const N: usize>(
    work: &'w mut Workspace<'_>,
    parts: [usize; N],
    workspace: usize,
) -> Result<([Bytes<'w>; N], Bytes<'w>), Error> {
    let total = parts
        .iter()
        .try_fold(workspace, |sum, &bytes| sum.checked_add(bytes))
        .ok_or_else(no_memory)?;
    let bytes = work.byte_scratch(total)?;
    Ok(split_parts(bytes, parts))
}

/// The first `len` elements of a part of the scratch.
#[inline]
pub(crate) fn elements<T: Copy>(
    bytes: &mut [MaybeUninit<u8>],
    len: usize,
) -> Result<&mut [MaybeUninit<T>], Error> {
    // SAFETY: `MaybeUninit<T>` accepts any bytes, and it has no destructor.
    let (_, values, _) = unsafe { bytes.align_to_mut::<MaybeUninit<T>>() };
    values.get_mut(..len).ok_or_else(no_memory)
}

/// The first `len` elements of a part of the scratch, all set to `value`.
pub(crate) fn filled<T: Copy>(bytes: Bytes<'_>, len: usize, value: T) -> Result<&mut [T], Error> {
    let values = elements::<T>(bytes, len)?;
    values.iter_mut().for_each(|slot| {
        slot.write(value);
    });
    // SAFETY: the loop wrote every element.
    Ok(unsafe { &mut *(std::ptr::from_mut(values) as *mut [T]) })
}

/// An operand as the provider reads it: in place if it can, otherwise from a
/// compact copy in the scratch.
///
/// The provider has no conjugation flag and takes no negative strides.
pub(crate) struct Source<'a> {
    view: View<'a>,
    guard: HostGuard<'a>,
    conj: bool,
    /// Instead of the layout of the view.
    changed: Option<Layout>,
    /// Of the copy, if there is one.
    copied: Option<Layout>,
}

impl<'a> Source<'a> {
    #[inline]
    pub(crate) fn new(x: &Operand<'a>) -> Result<Self, Error> {
        let Operand::Read { view, conj } = *x else {
            // Only an operand that `aliases` names is ever donated.
            return Err(Error::Unsupported);
        };
        Ok(Self {
            view,
            guard: view.map()?,
            conj: conj && matches!(view.dtype(), DType::C32 | DType::C64),
            changed: None,
            copied: None,
        })
    }

    /// Transposes every matrix of the batch.
    pub(crate) fn transposed(self) -> Result<Self, Error> {
        self.relaid(|dims, strides| {
            dims.swap(0, 1);
            strides.swap(0, 1);
        })
    }

    /// The same elements with other axes, without an allocation.
    fn relaid(
        mut self,
        change: impl FnOnce(&mut Axes<usize>, &mut Axes<isize>),
    ) -> Result<Self, Error> {
        let layout = self.layout();
        let mut dims = layout.dims().iter().copied().collect();
        let mut strides = layout.strides().iter().copied().collect();
        change(&mut dims, &mut strides);
        let layout = Layout::new(&dims, &strides, layout.offset());
        self.changed = Some(layout.map_err(TensorError::from)?);
        Ok(self)
    }

    /// Reads the axes in another order: axis `k` is axis `axes[k]` of now.
    pub(crate) fn permuted(self, axes: &[usize]) -> Result<Self, Error> {
        self.relaid(|dims, strides| {
            *dims = axes.iter().map(|&axis| dims[axis]).collect();
            *strides = axes.iter().map(|&axis| strides[axis]).collect();
        })
    }

    /// Conjugates every element.
    pub(crate) fn conjugated(mut self) -> Self {
        self.conj ^= matches!(self.view.dtype(), DType::C32 | DType::C64);
        self
    }

    /// Reads a batch of vectors `[n, batch...]` as matrices `[n, 1, batch...]`.
    pub(crate) fn column(self) -> Result<Self, Error> {
        self.relaid(|dims, strides| {
            dims.insert(1, 1);
            // The stride of an axis with one element does not matter.
            strides.insert(1, 0);
        })
    }

    #[inline]
    fn layout(&self) -> &Layout {
        self.changed.as_ref().unwrap_or(self.view.layout())
    }

    #[inline]
    pub(crate) fn dims(&self) -> &[usize] {
        self.layout().dims()
    }

    /// Rows, columns, and the number of matrices.
    #[inline]
    pub(crate) fn matrices(&self) -> Result<(usize, usize, usize), Error> {
        match self.dims() {
            [m, n, batch @ ..] => Ok((*m, *n, batch.iter().product())),
            _ => Err(Error::Shape),
        }
    }

    /// Whether there is no element.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        count(self.layout()) == 0
    }

    /// Plans the read and returns the size of the part of the scratch that
    /// [`read`](Self::read) needs: zero when the operand is read in place.
    #[inline]
    pub(crate) fn plan<T: Scalar>(&mut self) -> Result<usize, Error> {
        if self.conj || self.layout().strides().iter().any(|&stride| stride < 0) {
            return self.plan_copy::<T>();
        }
        Ok(0)
    }

    /// As [`plan`](Self::plan), for a read by [`slice`](Self::slice).
    #[inline]
    pub(crate) fn plan_slice<T: Scalar>(&mut self) -> Result<usize, Error> {
        if self.conj || !self.layout().is_contiguous() {
            return self.plan_copy::<T>();
        }
        Ok(0)
    }

    /// Plans a copy that the provider may overwrite, for [`load`](Self::load).
    #[inline]
    pub(crate) fn plan_load<T: Scalar>(&mut self) -> Result<usize, Error> {
        self.plan_copy::<T>()
    }

    /// How many elements a copy planned by [`plan_load`](Self::plan_load)
    /// rearranges: none if the operand is compact as it is.
    #[inline]
    pub(crate) fn rearranged(&self) -> usize {
        if self.conj || !self.layout().is_contiguous() {
            count(self.layout())
        } else {
            0
        }
    }

    fn plan_copy<T: Scalar>(&mut self) -> Result<usize, Error> {
        let compact = Layout::compact(self.dims()).map_err(TensorError::from)?;
        let bytes = part::<T>(count(&compact))?;
        self.copied = Some(compact);
        Ok(bytes)
    }

    /// How many elements the planned read copies.
    #[inline]
    pub(crate) fn copies(&self) -> usize {
        self.copied.as_ref().map_or(0, count)
    }

    /// The elements as they are stored, without the conjugation.
    #[inline]
    fn stored<'s, T: Scalar>(&'s self) -> Result<RawStridedRef<'s, T>, Error> {
        let source = self.guard.host::<T>()?;
        Ok(match &self.changed {
            None => source,
            // INVARIANT: `self.changed` was built by `relaid` from `self.view.layout()`,
            // preserving the exact set of reachable elements in `source.data()`.
            // SAFETY: every index reachable by `layout` from `source.offset()` lies
            // inside `source.data()`.
            Some(layout) => unsafe {
                RawStridedRef::new_unchecked(
                    source.data(),
                    layout.dims(),
                    layout.strides(),
                    source.offset(),
                )
            },
        })
    }

    /// A compact copy in the scratch, planned by
    /// [`plan_load`](Self::plan_load), that the provider may overwrite.
    pub(crate) fn load<'w, T: Scalar>(
        &self,
        scratch: Bytes<'w>,
        exec: &mut Exec<'_>,
    ) -> Result<&'w mut [T], Error> {
        let compact = self.copied.as_ref().ok_or(Error::Layout)?;
        copy(&self.stored()?, self.conj, compact, scratch, exec)
    }

    /// The planned read.
    #[inline]
    pub(crate) fn read<'s, T: Scalar>(
        &'s self,
        scratch: &'s mut [MaybeUninit<u8>],
        exec: &mut Exec<'_>,
    ) -> Result<RawStridedRef<'s, T>, Error> {
        let source = self.stored()?;
        match &self.copied {
            None => Ok(source),
            Some(compact) => {
                let values = copy(&source, self.conj, compact, scratch, exec)?;
                Ok(compact.raw_ref(values).map_err(TensorError::from)?)
            }
        }
    }

    /// The planned read of all elements in column-major order.
    #[inline]
    pub(crate) fn slice<'s, T: Scalar>(
        &'s self,
        scratch: &'s mut [MaybeUninit<u8>],
        exec: &mut Exec<'_>,
    ) -> Result<&'s [T], Error> {
        // The span of a contiguous layout is exactly its elements.
        let read = self.read(scratch, exec)?;
        debug_assert_eq!(read.data().len(), count(self.layout()));
        Ok(read.data())
    }
}

/// The number of elements of a layout, which was checked when it was made.
#[inline]
pub(crate) fn count(layout: &Layout) -> usize {
    layout.dims().iter().product()
}

/// The strides of a compact tensor. They saturate, which only a tensor without
/// elements can reach.
#[inline]
pub(crate) fn compact_strides(dims: &[usize]) -> Axes<isize> {
    let mut stride = 1_isize;
    dims.iter()
        .map(|&dim| {
            let next = stride.saturating_mul(dim as isize);
            std::mem::replace(&mut stride, next)
        })
        .collect()
}

/// Copies `source`, conjugated if `conj`, into the scratch.
#[cold]
fn copy<'s, T: Scalar>(
    source: &RawStridedRef<'_, T>,
    conj: bool,
    compact: &Layout,
    scratch: &'s mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<&'s mut [T], Error> {
    let values = elements::<T>(scratch, count(compact))?;
    {
        // INVARIANT: `compact` is `Layout::compact(dims)` and `values.len() == count(compact)`.
        // SAFETY: every index reachable by `compact` from offset 0 lies in `values`.
        let mut target = unsafe {
            RawStridedMut::new_unchecked(&mut *values, compact.dims(), compact.strides(), 0)
        };
        if conj {
            strided_basic::replay_map_raw_uninit(
                &mut target,
                source,
                |value: T| value.conjugate(),
                exec.token(),
            )
        } else {
            strided_basic::replay_copy_raw_uninit(&mut target, source, exec.token())
        }
        .map_err(TensorError::from)?;
    }
    // SAFETY: the copy wrote every element of the compact target, which are all
    // elements of `values`.
    Ok(unsafe { &mut *(std::ptr::from_mut(values) as *mut [T]) })
}

/// The elements of a compact target, which the provider overwrites.
pub(crate) enum Slots<'g, T> {
    Fresh(FreshGuard<'g, T>),
    Initialised(WriteGuard<'g, T>),
}

impl<'g, T: Element> Slots<'g, T> {
    #[inline(always)]
    pub(crate) fn new(y: &'g mut Target<'_>) -> Result<Self, Error> {
        if y.is_fresh() {
            return Ok(Self::Fresh(y.acquire_fresh()?));
        }
        if !y.layout().is_contiguous() {
            return Err(Error::Layout);
        }
        Ok(Self::Initialised(y.acquire_mut()?))
    }

    /// The elements in column-major order, for the outputs of the provider.
    ///
    /// Whoever gets them must not make one uninitialised, because the target
    /// may be a tensor of the caller. The provider and this module only write
    /// values.
    #[inline]
    pub(crate) fn slots(&mut self) -> &mut [MaybeUninit<T>] {
        match self {
            Self::Fresh(guard) => guard.as_mut_slice(),
            Self::Initialised(guard) => {
                let values = guard.as_mut_slice();
                // SAFETY: `MaybeUninit<T>` has the layout of `T`, the borrow is
                // exclusive, and `T` is `Copy`, so overwriting drops nothing.
                // Every user in this crate writes whole values only, so the
                // elements stay initialised also after a failure (K5).
                unsafe { &mut *(std::ptr::from_mut(values) as *mut [MaybeUninit<T>]) }
            }
        }
    }

    /// The elements after the provider has written them.
    ///
    /// # Safety
    /// Every element is initialised.
    #[inline]
    pub(crate) unsafe fn written(&mut self) -> &mut [T] {
        // SAFETY: the caller vouches for the values.
        unsafe { written(self.slots()) }
    }

    /// Finishes the target.
    ///
    /// # Safety
    /// Every element holds its result.
    #[inline]
    pub(crate) unsafe fn finish(self) {
        // SAFETY (K2): the caller vouches for the values, and a contiguous
        // target has no other elements.
        match self {
            Self::Fresh(guard) => unsafe { guard.finish() },
            Self::Initialised(guard) => unsafe { guard.finish() },
        }
    }

    /// Finishes a target without elements. One that has some stays unfinished,
    /// which the entry reports.
    pub(crate) fn write_none(mut self) {
        if self.slots().is_empty() {
            // SAFETY: there is no element.
            unsafe { self.finish() };
        }
    }

    /// Writes the value for every position and finishes the target.
    pub(crate) fn write(mut self, value: impl Fn(usize) -> T) {
        for (index, slot) in self.slots().iter_mut().enumerate() {
            slot.write(value(index));
        }
        // SAFETY: the loop wrote every element.
        unsafe { self.finish() };
    }
}

/// The element at `index` of a batch of `n x n` identities.
#[inline]
pub(crate) fn identity<T: Scalar>(n: usize, index: usize) -> T {
    if (index % (n * n)).is_multiple_of(n + 1) {
        T::ONE
    } else {
        T::default()
    }
}

impl<T: Scalar> Slots<'_, T> {
    /// Fills a batch of `n x n` matrices with the identity and finishes the
    /// target: the factors of a matrix without elements.
    pub(crate) fn write_identity(self, n: usize) {
        self.write(|index| identity(n, index));
    }
}

/// Reads parities or other full results that the provider left in the scratch.
///
/// # Safety
/// Every element is initialised.
pub(crate) unsafe fn assume_init<T>(values: &[MaybeUninit<T>]) -> &[T] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`; the caller vouches for
    // the values.
    unsafe { &*(std::ptr::from_ref(values) as *const [T]) }
}

/// As [`assume_init`], for results that are changed in place.
///
/// # Safety
/// Every element is initialised.
#[inline]
pub(crate) unsafe fn written<T>(values: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`; the caller vouches for
    // the values.
    unsafe { &mut *(std::ptr::from_mut(values) as *mut [T]) }
}

#[cfg(test)]
mod tests;
