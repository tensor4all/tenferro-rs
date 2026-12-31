//! Norms of vectors and matrices, along any axes.

use num_traits::{Float, One, Zero};
use strided_basic::{nan_propagating_maximum, nan_propagating_minimum};
use strided_view::{RawStridedMut, StridedError, StridedView, StridedViewMut};
use tcontract_exec::Exec;
use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::{DType, Element, TensorError},
};
use tlinalg::Op as Provider;

use crate::{
    error::LinalgError,
    kernel::{
        assume_init, compact_strides, elements, filled, overwrite_only, part, provide, real, run,
        run_with_parts, scratch, Axes, Bytes, Kernel, Scalar, Slots, Source,
    },
};

/// Which norm [`Norm`] computes.
///
/// Over two axes this is a norm of the matrix they form, otherwise a norm of all
/// reduced elements as one vector.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_linalg::NormOrd;
/// assert_eq!(NormOrd::default(), NormOrd::Frobenius);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum NormOrd {
    /// Square root of the sum of `|x|^2`.
    #[default]
    Frobenius,
    /// The number of elements that are not zero; NaN counts.
    Zero,
    /// Largest `|x|`; of a matrix the largest sum of `|x|` along a row.
    Inf,
    /// Smallest `|x|`; of a matrix the smallest sum of `|x|` along a row.
    NegInf,
    /// `(sum |x|^p)^(1/p)`. Of a matrix, `1` and `-1` are the largest and the
    /// smallest sum of `|x|` along a column, and `2` and `-2` the largest and the
    /// smallest singular value.
    ///
    /// The real dtype must hold both exponents, `p` and `1 / p`, as finite numbers
    /// that are not zero; another order is
    /// [`LinalgError::InvalidArgument`](crate::LinalgError::InvalidArgument). The
    /// root multiplies the relative rounding error of the sum by `1 / |p|`, so
    /// for an order near zero the norm can lose all digits.
    P(f64),
}

/// Norm of a tensor over some or all of its axes, as a real tensor.
///
/// The reduced axes are gone from the result, or have extent one with
/// [`keep_dims`](Self::keep_dims). For a matrix norm the first of the two axes
/// is that of the rows. Without any axis every element is a vector of its own,
/// so the result is `|x|` for every order.
///
/// A NaN among the elements gives NaN, except that [`NormOrd::Zero`] counts it
/// and that a matrix with one has no singular values, which is a
/// [`LinalgError`](crate::LinalgError). Powers are summed as they are, so they
/// can overflow although the norm itself would not. The largest and the smallest
/// of no elements do not exist, which is
/// [`Error::Shape`](tenferro_core::op::Error::Shape).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::{Norm, NormOrd};
/// let mut engine = tenferro_cpu::one_route::serial();
/// let a = Tensor::new([2, 2], &[3.0, 4.0, 0.0, -1.0])?;
/// // The norm of every column.
/// let y = apply(&Norm::default().axes([0]), &mut engine, [&a])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), [5.0, 1.0]);
/// // The largest sum along a column.
/// let y = apply(&Norm::new(NormOrd::P(1.0)), &mut engine, [&a])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), [7.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Norm {
    ord: NormOrd,
    axes: Option<Axes<isize>>,
    keep_dims: bool,
}

/// One reduction, along an axis of what the reductions before it left.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Step {
    axis: usize,
    fold: Fold,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum Fold {
    #[default]
    Sum,
    Max,
    Min,
}

/// What is computed over the reduced axes.
enum Plan {
    /// `|x|` of every element.
    Modulus,
    /// The largest or the smallest singular value.
    Spectral { largest: bool },
    /// Reductions of a function of the elements.
    Reduce(Axes<Step>),
}

impl Norm {
    /// The norm `ord` over all axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_one_route_linalg::{Norm, NormOrd};
    /// assert_eq!(Norm::new(NormOrd::Frobenius), Norm::default());
    /// ```
    pub fn new(ord: NormOrd) -> Self {
        Self {
            ord,
            ..Self::default()
        }
    }

    /// Reduces only `axes`. A negative axis counts from the end: `-1` is the
    /// last one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_one_route_linalg::Norm;
    /// let rows = Norm::default().axes([-1]);
    /// assert_ne!(rows, Norm::default());
    /// ```
    #[must_use = "returns the changed norm; write `let norm = norm.axes([0]);`"]
    pub fn axes(mut self, axes: impl IntoIterator<Item = isize>) -> Self {
        self.axes = Some(axes.into_iter().collect());
        self
    }

    /// Keeps the reduced axes with extent one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{op::apply, tensor::Tensor};
    /// use tenferro_one_route_linalg::Norm;
    /// let a = Tensor::new([1, 2], &[3.0, 4.0])?;
    /// let op = Norm::default().keep_dims(true);
    /// let y = apply(&op, &mut tenferro_cpu::one_route::serial(), [&a])?;
    /// assert_eq!(y.layout().dims(), [1, 1]);
    /// # Ok::<(), tenferro_core::op::Error>(())
    /// ```
    #[must_use = "returns the changed norm; write `let norm = norm.keep_dims(true);`"]
    pub fn keep_dims(mut self, keep_dims: bool) -> Self {
        self.keep_dims = keep_dims;
        self
    }

    /// The reduced axes of a tensor with `rank` axes, in the order given.
    fn reduced(&self, rank: usize) -> Result<Axes<usize>, Error> {
        let Some(axes) = &self.axes else {
            return Ok((0..rank).collect());
        };
        let mut reduced = Axes::new();
        for &axis in axes {
            let axis = if axis < 0 {
                axis.checked_add_unsigned(rank)
            } else {
                Some(axis)
            };
            let axis = axis.and_then(|axis| usize::try_from(axis).ok());
            match axis.filter(|axis| *axis < rank && !reduced.contains(axis)) {
                Some(axis) => reduced.push(axis),
                None => return Err(Error::Shape),
            }
        }
        Ok(reduced)
    }

    /// How to compute this norm over the axes `reduced`.
    fn plan(&self, reduced: &[usize]) -> Plan {
        // Each step sees the axes that the steps before it left.
        let steps = |given: &[(usize, Fold)]| {
            let left = |k: usize| {
                let (axis, fold) = given[k];
                let gone = given[..k].iter().filter(|(before, _)| *before < axis);
                let axis = axis - gone.count();
                Step { axis, fold }
            };
            Plan::Reduce((0..given.len()).map(left).collect())
        };
        let (rows, columns) = match (reduced, self.ord) {
            ([], _) => return Plan::Modulus,
            (_, NormOrd::P(p)) if reduced.len() == 2 && p.abs() == 2.0 => {
                return Plan::Spectral { largest: p > 0.0 }
            }
            (&[rows, columns], _) => (rows, columns),
            _ => (0, 0),
        };
        let is_matrix = reduced.len() == 2;
        let fold = match self.ord {
            NormOrd::P(1.0) if is_matrix => {
                return steps(&[(rows, Fold::Sum), (columns, Fold::Max)])
            }
            NormOrd::P(-1.0) if is_matrix => {
                return steps(&[(rows, Fold::Sum), (columns, Fold::Min)])
            }
            NormOrd::Inf if is_matrix => return steps(&[(columns, Fold::Sum), (rows, Fold::Max)]),
            NormOrd::NegInf if is_matrix => {
                return steps(&[(columns, Fold::Sum), (rows, Fold::Min)])
            }
            NormOrd::Inf => Fold::Max,
            NormOrd::NegInf => Fold::Min,
            _ => Fold::Sum,
        };
        let mut given: Axes<(usize, Fold)> = reduced.iter().map(|&axis| (axis, fold)).collect();
        given.sort_unstable_by_key(|&(axis, _)| axis);
        steps(&given)
    }
}

/// A function of the elements, and what makes the norm out of its reduction.
enum Terms<R> {
    Modulus,
    Square,
    NotZero,
    Power(R),
}

fn view_error(error: StridedError) -> Error {
    TensorError::from(error).into()
}

/// Reduces `map(x)` along one axis into a compact `y`.
fn reduce_axis<S: Element, R: Element + Float>(
    x: &StridedView<'_, S>,
    step: Step,
    map: impl Fn(S) -> R + Sync,
    y: &mut [R],
    exec: &mut Exec<'_>,
) -> Result<(), Error> {
    let mut dims: Axes<usize> = x.dims().iter().copied().collect();
    dims.remove(step.axis);
    let strides = compact_strides(&dims);
    let mut y = StridedViewMut::<R>::new(y, &dims, &strides, 0).map_err(view_error)?;
    let (axis, exec) = (step.axis, exec.token());
    match step.fold {
        Fold::Sum => {
            strided_basic::reduce_axis_into(&mut y, x, axis, map, |a, b| a + b, R::zero(), exec)
        }
        Fold::Max => {
            let (fold, start) = (nan_propagating_maximum, R::neg_infinity());
            strided_basic::reduce_axis_into(&mut y, x, axis, map, fold, start, exec)
        }
        Fold::Min => {
            let (fold, start) = (nan_propagating_minimum, R::infinity());
            strided_basic::reduce_axis_into(&mut y, x, axis, map, fold, start, exec)
        }
    }
    .map_err(view_error)
}

/// Runs all steps, the first of them on `map(x)`, into a compact `y`.
fn reduce<T: Scalar>(
    x: &StridedView<'_, T>,
    steps: &[Step],
    map: impl Fn(T) -> T::RealElement + Sync,
    y: &mut [T::RealElement],
    [one, other]: [Bytes<'_>; 2],
    exec: &mut Exec<'_>,
) -> Result<(), Error> {
    type Real<T> = <T as Scalar>::RealElement;
    let (first, middle, last) = match steps {
        [] => return Err(Error::Shape),
        [only] => return reduce_axis(x, *only, map, y, exec),
        [first, middle @ .., last] => (first, middle, last),
    };
    if let ([value], true) = (&mut *y, steps.iter().all(|step| step.fold == first.fold)) {
        // One pass over everything.
        let (zero, exec) = (Real::<T>::zero(), exec.token());
        *value = match first.fold {
            Fold::Sum => strided_basic::reduce(x, map, |a, b| a + b, zero, exec),
            Fold::Max => {
                let start = Real::<T>::neg_infinity();
                strided_basic::reduce(x, map, nan_propagating_maximum, start, exec)
            }
            Fold::Min => {
                let start = Real::<T>::infinity();
                strided_basic::reduce(x, map, nan_propagating_minimum, start, exec)
            }
        }
        .map_err(view_error)?;
        return Ok(());
    }
    let mut dims: Axes<usize> = x.dims().iter().copied().collect();
    dims.remove(first.axis);
    let zero = Real::<T>::zero();
    let mut from = filled(one, dims.iter().product(), zero)?;
    let mut to: &mut [Real<T>] = &mut [];
    if let Some(step) = middle.first() {
        let len = dims.iter().product::<usize>() / dims[step.axis];
        to = filled(other, len, zero)?;
    }
    reduce_axis(x, *first, map, from, exec)?;
    for step in middle {
        let len = dims.iter().product::<usize>() / dims[step.axis];
        let x = StridedView::<Real<T>>::new(from, &dims, &compact_strides(&dims), 0)
            .map_err(view_error)?;
        reduce_axis(&x, *step, |x| x, &mut to[..len], exec)?;
        dims.remove(step.axis);
        std::mem::swap(&mut from, &mut to);
    }
    let x =
        StridedView::<Real<T>>::new(from, &dims, &compact_strides(&dims), 0).map_err(view_error)?;
    reduce_axis(&x, *last, |x| x, y, exec)
}

impl Norm {
    /// Norms from reductions of a function of the elements.
    fn reductions<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &Operand<'_>,
        steps: &[Step],
        mut y: Slots<'_, T::RealElement>,
    ) -> Result<(), Error> {
        let Operand::Read { view, .. } = *x else {
            return Err(Error::Unsupported);
        };
        let zero = T::RealElement::zero();
        let terms = match self.ord {
            NormOrd::Frobenius | NormOrd::P(2.0) => Terms::Square,
            NormOrd::Zero => Terms::NotZero,
            NormOrd::Inf | NormOrd::NegInf => Terms::Modulus,
            NormOrd::P(p) if p == 1.0 || (p == -1.0 && steps.last().is_some_and(is_extreme)) => {
                Terms::Modulus
            }
            NormOrd::P(p) => Terms::Power(T::nearest(p)),
        };
        for slot in y.slots() {
            slot.write(zero);
        }
        // SAFETY: the loop wrote every element.
        let values = unsafe { y.written() };
        let dims = view.layout().dims();
        // Every reduction of no elements that the shape rule permits is zero.
        if !dims.contains(&0) {
            let guard = view.map()?;
            let raw = guard.host::<T>()?;
            let x = StridedView::<T>::new(raw.data(), raw.dims(), raw.strides(), raw.offset())
                .map_err(view_error)?;
            let len: usize = dims.iter().product();
            let one = steps.first().map_or(0, |first| len / dims[first.axis]);
            let parts = match steps.len() {
                0 | 1 => [0, 0],
                2 => [part::<T::RealElement>(one)?, 0],
                _ => [part::<T::RealElement>(one)?; 2],
            };
            provide(e, |exec, mut work| {
                let (parts, _) = scratch(&mut work, parts, 0)?;
                match terms {
                    Terms::Modulus => reduce(&x, steps, T::modulus, values, parts, exec),
                    Terms::Square => reduce(&x, steps, T::square, values, parts, exec),
                    Terms::NotZero => {
                        let one = T::RealElement::one();
                        let count = |x: T| if x == T::default() { zero } else { one };
                        reduce(&x, steps, count, values, parts, exec)
                    }
                    Terms::Power(p) => {
                        reduce(&x, steps, |x: T| x.modulus().powf(p), values, parts, exec)
                    }
                }
            })?;
        }
        // Sequential: one step for each norm, after a reduction that visits all of
        // its elements.
        match (terms, self.ord) {
            (Terms::Square, _) => values.iter_mut().for_each(|y| *y = y.sqrt()),
            (Terms::Power(_), NormOrd::P(p)) => {
                let root = T::nearest(1.0 / p);
                values.iter_mut().for_each(|y| *y = y.powf(root));
            }
            _ => {}
        }
        // SAFETY (K2): every element was zero, and then became its norm.
        unsafe { y.finish() };
        Ok(())
    }
}

fn is_extreme(step: &Step) -> bool {
    step.fold != Fold::Sum
}

/// `|x|` of every element.
fn moduli<T: Scalar>(
    e: &mut Execution<'_>,
    x: &Operand<'_>,
    mut y: Slots<'_, T::RealElement>,
) -> Result<(), Error> {
    let Operand::Read { view, .. } = *x else {
        return Err(Error::Unsupported);
    };
    let guard = view.map()?;
    let x = guard.host::<T>()?;
    provide(e, |exec, _| {
        let strides = compact_strides(x.dims());
        let mut y = RawStridedMut::new(y.slots(), x.dims(), &strides, 0).map_err(view_error)?;
        strided_basic::replay_map_raw_uninit(&mut y, &x, T::modulus, exec.token())
            .map_err(view_error)
    })?;
    // SAFETY (K2): the map wrote every element.
    unsafe { y.finish() };
    Ok(())
}

/// The largest or the smallest singular value of every matrix that the axes
/// `reduced` form.
fn spectral<T: Scalar>(
    e: &mut Execution<'_>,
    x: &Operand<'_>,
    reduced: &[usize],
    largest: bool,
    mut y: Slots<'_, T::RealElement>,
) -> Result<(), Error> {
    let Operand::Read { view, .. } = *x else {
        return Err(Error::Unsupported);
    };
    let kept = (0..view.layout().dims().len()).filter(|axis| !reduced.contains(axis));
    let order: Axes<usize> = reduced.iter().copied().chain(kept).collect();
    // The conjugate has the same singular values.
    let mut x = Source::new(&Operand::Read { view, conj: false })?.permuted(&order)?;
    let (m, n, batch) = x.matrices()?;
    if x.is_empty() {
        // The matrices have elements, by the shape rule; so there is none.
        y.write_none();
        return Ok(());
    }
    let k = m.min(n);
    provide(e, |exec, mut work| {
        let parts = [x.plan::<T>()?, part::<T::RealElement>(k * batch)?];
        work.count_packed(x.copies());
        run_with_parts(&mut work, exec, parts, |exec, [copied, s], workspace| {
            let x = x.read::<T>(copied, exec)?;
            let s = elements::<T::RealElement>(s, k * batch)?;
            tlinalg::svd::svd_values_into(Provider::SvdValues, x, s, workspace, exec)?;
            // SAFETY: the provider wrote every singular value.
            let s = unsafe { assume_init(s) };
            for (slot, s) in y.slots().iter_mut().zip(s.chunks_exact(k)) {
                let s = s.iter().copied();
                slot.write(if largest {
                    s.fold(T::RealElement::neg_infinity(), nan_propagating_maximum)
                } else {
                    s.fold(T::RealElement::infinity(), nan_propagating_minimum)
                });
            }
            Ok(())
        })
    })?;
    // SAFETY (K2): there is one matrix for each element, and the loop wrote the
    // norm of every matrix.
    unsafe { y.finish() };
    Ok(())
}

impl Kernel for Norm {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([x @ Operand::Read { view, .. }], [y]) = (x, y) else {
            return Err(Error::Shape);
        };
        let reduced = self.reduced(view.layout().dims().len())?;
        let y = Slots::<T::RealElement>::new(y)?;
        match self.plan(&reduced) {
            Plan::Modulus => moduli::<T>(e, x, y),
            Plan::Spectral { largest } => spectral::<T>(e, x, &reduced, largest, y),
            Plan::Reduce(steps) => self.reductions::<T>(e, x, &steps, y),
        }
    }
}

impl Op for Norm {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else {
            return Err(Error::Shape);
        };
        let dtype = real(x.dtype)?;
        if let NormOrd::P(p) = self.ord {
            // What the kernel raises to: `p` and its inverse, in the real dtype.
            let held = |x: f64| match dtype {
                DType::F32 => (x as f32).is_finite() && x as f32 != 0.0,
                _ => x.is_finite() && x != 0.0,
            };
            if !(held(p) && held(1.0 / p)) {
                return Err(LinalgError::InvalidArgument {
                    op: "norm",
                    argument: "ord",
                    message: format!(
                        "the order p and 1 / p must be finite and not zero as {dtype:?}, got \
                         {p:e}; use `NormOrd::Zero` to count the elements that are not zero, \
                         or `NormOrd::Inf` or `NormOrd::NegInf` for an extreme"
                    ),
                }
                .into());
            }
        }
        let reduced = self.reduced(x.dims.len())?;
        // There is no largest or smallest of nothing.
        let mut not_empty = |axis: usize| cx.at_least(x.dims[axis], Dim::new(1));
        match self.plan(&reduced) {
            Plan::Modulus => {}
            Plan::Spectral { .. } => reduced.iter().try_for_each(|&axis| not_empty(axis))?,
            Plan::Reduce(steps) => {
                if let ([rows, columns], [sum, extreme]) = (&reduced[..], &steps[..]) {
                    if sum.fold == Fold::Sum && is_extreme(extreme) {
                        let by_column = matches!(self.ord, NormOrd::P(_));
                        not_empty(if by_column { *columns } else { *rows })?;
                    }
                } else if steps.iter().all(is_extreme) {
                    reduced.iter().try_for_each(|&axis| not_empty(axis))?;
                }
            }
        }
        let (mut dims, mut rank) = (x.dims.clone(), 0);
        for (axis, &dim) in x.dims.iter().enumerate() {
            let is_reduced = reduced.contains(&axis);
            if self.keep_dims || !is_reduced {
                dims[rank] = if is_reduced { Dim::new(1) } else { dim };
                rank += 1;
            }
        }
        y.push(Meta::new(dtype, Dims::from(&dims[..rank])));
        Ok(())
    }

    #[inline]
    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}
