//! The compact state of a Householder QR.
//!
//! The provider has functions on slices and no type for the state
//! (tlinalg-rs#171). [`HouseholderQr`] is that type: it holds the two tensors
//! and does not show them, because what they contain is the provider's choice.
//! Each method runs one op through the public entry, so the state follows the
//! rules of all other tensors. The ops are private for the same reason.

use std::{fmt, ops::Range};

use tenferro_core::{
    engine::{Engine, EngineTarget, Execution},
    op::{
        apply, apply_outputs, Alias, Call, Dim, Error, Input, Meta, Metas, Op, Operand, Shapes,
        Support,
    },
    target::{Target, TargetMeta},
    tensor::Tensor,
};
use tlinalg::{
    householder::{self, AppendShape, FromFactorsShape},
    Op as Provider,
};

use crate::{
    error::failed,
    kernel::{
        count, in_place, matrix, min_extent, overwrite_only, provide, push_matrix, push_vector,
        run, run_with_parts, run_workspace, same_batch, scratch, Kernel, Scalar, Slots, Source,
    },
    options::QrGauge,
};

/// QR of a batch of matrices `[m, n, batch...]` as Householder reflectors, to
/// which columns can be appended and whose `q` is applied without forming it.
///
/// Unlike [`Qr`](crate::Qr), it also gives the columns of the full unitary
/// `m x m` factor. In what follows `k = min(m, n)`.
///
/// **Gauge.** [`QrGauge::PositiveDiagonal`] makes the diagonal of `r` real and
/// not negative, up to rounding for complex elements, and changes the first `k`
/// columns of `q` to match. A state has a rule of its own for an infinite or NaN
/// entry on the diagonal: a complex one spreads through its row and column. Use
/// the same gauge in all calls whose results are combined.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::Tensor;
/// use tenferro_one_route_linalg::{HouseholderQr, QrGauge};
/// let mut engine = tenferro_cpu::one_route::serial();
/// let first = Tensor::new([2, 1], &[3.0, 4.0])?;
/// let second = Tensor::new([2, 1], &[1.0, 2.0])?;
/// let qr = HouseholderQr::factor(&mut engine, &first)?.append(&mut engine, &second)?;
/// let r = qr.r(&mut engine, QrGauge::PositiveDiagonal)?;
/// assert_eq!(r.layout().dims(), [2, 2]);
/// assert!((r.map()?.host::<f64>()?.data()[0] - 5.0).abs() < 1e-12);
/// // `q r` is the matrix with both columns.
/// let a = qr.apply_q(&mut engine, &r, QrGauge::PositiveDiagonal)?;
/// assert!((a.map()?.host::<f64>()?.data()[3] - 2.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
pub struct HouseholderQr {
    /// `[m, n, batch...]`.
    packed: Tensor,
    /// `[k, batch...]`.
    coefficients: Tensor,
}

impl fmt::Debug for HouseholderQr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HouseholderQr")
            .field("dtype", &self.packed.dtype())
            .field("dims", &self.packed.layout().dims())
            .finish_non_exhaustive()
    }
}

impl HouseholderQr {
    fn new(outputs: Vec<Tensor>) -> Result<Self, Error> {
        match <[Tensor; 2]>::try_from(outputs) {
            Ok([packed, coefficients]) => Ok(Self {
                packed,
                coefficients,
            }),
            Err(_) => Err(Error::Shape),
        }
    }

    fn inputs(&self) -> [Input<'_>; 2] {
        [(&self.packed).into(), (&self.coefficients).into()]
    }

    /// Factors `a`. If `a` is consumed, the state takes over its storage.
    ///
    /// # Errors
    /// [`Error::Shape`] if `a` has fewer than two axes, [`Error::Unsupported`]
    /// if its element type is not one of the four of this crate, and the other
    /// errors of [`apply_outputs`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// use tenferro_one_route_linalg::HouseholderQr;
    /// let a = Tensor::new([2, 1], &[3.0, 4.0])?;
    /// HouseholderQr::factor(&mut tenferro_cpu::one_route::serial(), a)?;
    /// # Ok::<(), tenferro_core::op::Error>(())
    /// ```
    pub fn factor<'x>(engine: &mut Engine, a: impl Into<Input<'x>>) -> Result<Self, Error> {
        Self::new(apply_outputs(&Factor, engine, [a.into()])?)
    }

    /// The state of the product `q r`, which is not formed.
    ///
    /// `q` is `[m, l, batch...]` and need not have orthonormal columns, and `r`
    /// is `[l, n, batch...]` with `l <= min(m, n)`.
    ///
    /// # Errors
    /// [`Error::Shape`] if the extents do not fit together or `l > min(m, n)`,
    /// [`Error::Unsupported`] if the element types differ,
    /// [`LinalgError::InvalidArgument`](crate::LinalgError::InvalidArgument) if
    /// `r` has an element other than zero below its diagonal, and the other
    /// errors of [`apply_outputs`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// use tenferro_one_route_linalg::HouseholderQr;
    /// let q = Tensor::new([2, 1], &[0.6, 0.8])?;
    /// let r = Tensor::new([1, 1], &[5.0])?;
    /// HouseholderQr::from_factors(&mut tenferro_cpu::one_route::serial(), &q, &r)?;
    /// # Ok::<(), tenferro_core::op::Error>(())
    /// ```
    pub fn from_factors<'x>(
        engine: &mut Engine,
        q: impl Into<Input<'x>>,
        r: impl Into<Input<'x>>,
    ) -> Result<Self, Error> {
        Self::new(apply_outputs(&FromFactors, engine, [q.into(), r.into()])?)
    }

    /// The state of `a` with the columns `block` (`[m, l, batch...]`) appended.
    /// The columns that `a` has are not factored again.
    ///
    /// # Errors
    /// [`Error::Shape`] if `block` has other rows or another batch than `a`,
    /// [`Error::Unsupported`] if it has another element type, and the other
    /// errors of [`apply_outputs`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Engine, op::Error, tensor::Tensor};
    /// use tenferro_one_route_linalg::HouseholderQr;
    /// fn grow(qr: &mut HouseholderQr, e: &mut Engine, column: &Tensor) -> Result<(), Error> {
    ///     *qr = qr.append(e, column)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn append<'x>(
        &self,
        engine: &mut Engine,
        block: impl Into<Input<'x>>,
    ) -> Result<Self, Error> {
        let block = block.into();
        // One lifetime for the operands of the call.
        fn append<'x>(
            engine: &mut Engine,
            [packed, coefficients]: [Input<'x>; 2],
            block: Input<'x>,
        ) -> Result<Vec<Tensor>, Error> {
            apply_outputs(&Append, engine, [packed, coefficients, block])
        }
        Self::new(append(engine, self.inputs(), block)?)
    }

    /// The factor `r` (`[k, n, batch...]`), upper trapezoidal.
    ///
    /// # Errors
    /// [`Error::Placement`] if `engine` does not execute on the host, where the
    /// state is, and the other errors of [`apply`]. The shapes of a state
    /// always fit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Engine, op::Error, tensor::Tensor};
    /// use tenferro_one_route_linalg::{HouseholderQr, QrGauge};
    /// fn r(qr: &HouseholderQr, e: &mut Engine) -> Result<Tensor, Error> {
    ///     qr.r(e, QrGauge::PositiveDiagonal)
    /// }
    /// ```
    pub fn r(&self, engine: &mut Engine, gauge: QrGauge) -> Result<Tensor, Error> {
        apply(&R { gauge }, engine, self.inputs())
    }

    /// Some columns of the full factor `q`, as `[m, columns.len(), batch...]`.
    ///
    /// The columns `0..k` are the thin factor. Those from `k` to `m` span the
    /// orthogonal complement of the columns of `a`; no gauge applies to them.
    ///
    /// # Errors
    /// Those of [`apply`]; [`Error::Shape`] if the range is reversed or goes
    /// beyond `m`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Engine, op::Error, tensor::Tensor};
    /// use tenferro_one_route_linalg::{HouseholderQr, QrGauge};
    /// fn first_two(qr: &HouseholderQr, e: &mut Engine) -> Result<Tensor, Error> {
    ///     qr.q_columns(e, 0..2, QrGauge::Raw)
    /// }
    /// ```
    pub fn q_columns(
        &self,
        engine: &mut Engine,
        columns: Range<usize>,
        gauge: QrGauge,
    ) -> Result<Tensor, Error> {
        let op = QColumns {
            start: columns.start,
            end: columns.end,
            gauge,
        };
        apply(&op, engine, self.inputs())
    }

    /// The product `q block` of the thin factor and a block `[k, l, batch...]`,
    /// without forming `q`.
    ///
    /// # Errors
    /// [`Error::Shape`] if `block` does not have `k` rows and the batch of the
    /// state, [`Error::Unsupported`] if it has another element type, and the
    /// other errors of [`apply`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Engine, op::Error, tensor::Tensor};
    /// use tenferro_one_route_linalg::{HouseholderQr, QrGauge};
    /// fn product(qr: &HouseholderQr, e: &mut Engine, x: &Tensor) -> Result<Tensor, Error> {
    ///     qr.apply_q(e, x, QrGauge::Raw)
    /// }
    /// ```
    pub fn apply_q<'x>(
        &self,
        engine: &mut Engine,
        block: impl Into<Input<'x>>,
        gauge: QrGauge,
    ) -> Result<Tensor, Error> {
        let block = block.into();
        fn product<'x>(
            engine: &mut Engine,
            op: &ApplyQ,
            [packed, coefficients]: [Input<'x>; 2],
            block: Input<'x>,
        ) -> Result<Tensor, Error> {
            apply(op, engine, [packed, coefficients, block])
        }
        product(engine, &ApplyQ { gauge }, self.inputs(), block)
    }
}

/// `m`, `n` and `k` of a state.
fn state(cx: &mut Shapes, packed: &Meta, coefficients: &Meta) -> Result<[Dim; 3], Error> {
    let (m, n) = matrix(packed)?;
    let k = min_extent(cx, m, n)?;
    if packed.dtype != coefficients.dtype || coefficients.dims.is_empty() {
        return Err(Error::Shape);
    }
    cx.same(coefficients.dims[0], k)?;
    same_batch(cx, &packed.dims[2..], &coefficients.dims[1..])?;
    Ok([m, n, k])
}

/// Requires `block` to be a batch of matrices with `rows` rows that belongs to
/// `like`, and returns its columns.
fn block_columns(cx: &mut Shapes, like: &Meta, block: &Meta, rows: Dim) -> Result<Dim, Error> {
    let (m, n) = matrix(block)?;
    if like.dtype != block.dtype {
        return Err(Error::Unsupported);
    }
    cx.same(m, rows)?;
    same_batch(cx, &like.dims[2..], &block.dims[2..])?;
    Ok(n)
}

fn push_state(like: &Meta, [m, n, k]: [Dim; 3], y: &mut Metas) {
    push_matrix(y, like, m, n);
    push_vector(y, like, k, like.dtype);
}

/// `a -> (packed, coefficients)`.
#[derive(Debug)]
struct Factor;

impl Kernel for Factor {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [packed, coefficients]) = (x, y) else {
            return Err(Error::Shape);
        };
        let (m, n, batch) = match packed.layout().dims() {
            [m, n, batch @ ..] => (*m, *n, batch.iter().product()),
            _ => return Err(Error::Shape),
        };
        if let Operand::Read { view, .. } = a {
            if !view.layout().is_contiguous() {
                e.count_packed(count(view.layout()));
            }
        }
        let mut coefficients = Slots::<T>::new(coefficients)?;
        packed.load(*a, |values: &mut [T]| {
            if values.is_empty() {
                return Ok(());
            }
            provide(e, |exec, mut work| {
                let op = Provider::HouseholderQr;
                run_workspace(&mut work, exec, |exec, workspace| {
                    householder::compact_factor_into(
                        op,
                        m,
                        n,
                        batch,
                        values,
                        coefficients.slots(),
                        workspace,
                        exec,
                    )
                })
            })
        })?;
        // SAFETY (K2): the provider succeeded, or there is no element.
        unsafe { coefficients.finish() };
        Ok(())
    }
}

impl Op for Factor {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        let k = min_extent(cx, m, n)?;
        push_state(a, [m, n, k], y);
        Ok(())
    }

    fn aliases(&self) -> &[Alias] {
        const { &in_place(0) }
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

/// `(q, r) -> (packed, coefficients)`.
#[derive(Debug)]
struct FromFactors;

impl Kernel for FromFactors {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([q, r], [packed, coefficients]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut q = Source::new(q)?;
        let mut r = Source::new(r)?;
        let (rows, q_cols, batch) = q.matrices()?;
        let (_, cols, _) = r.matrices()?;
        let shape = FromFactorsShape { rows, q_cols, cols };
        let mut packed = Slots::<T>::new(packed)?;
        let mut coefficients = Slots::<T>::new(coefficients)?;
        provide(e, |exec, mut work| {
            let parts = [q.plan_slice::<T>()?, r.plan_slice::<T>()?];
            work.count_packed(q.copies() + r.copies());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [q_copy, r_copy], workspace| {
                    householder::from_factors_into(
                        Provider::HouseholderQrFromFactors,
                        shape,
                        batch,
                        q.slice::<T>(q_copy, exec)?,
                        r.slice::<T>(r_copy, exec)?,
                        packed.slots(),
                        coefficients.slots(),
                        workspace,
                        exec,
                    )?;
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe {
            packed.finish();
            coefficients.finish();
        }
        Ok(())
    }
}

impl Op for FromFactors {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [q, r] = x else {
            return Err(Error::Shape);
        };
        let (m, l) = matrix(q)?;
        let n = block_columns(cx, q, r, l)?;
        let k = min_extent(cx, m, n)?;
        cx.at_least(k, l)?;
        push_state(q, [m, n, k], y);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

/// `(packed, coefficients, block) -> (packed, coefficients)`.
#[derive(Debug)]
struct Append;

impl Kernel for Append {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([packed, coefficients, block], [new_packed, new_coefficients]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut packed = Source::new(packed)?;
        let mut coefficients = Source::new(coefficients)?;
        let mut block = Source::new(block)?;
        let (rows, cols, batch) = packed.matrices()?;
        let (_, block_cols, _) = block.matrices()?;
        let shape = AppendShape {
            rows,
            cols,
            block_cols,
        };
        let mut new_packed = Slots::<T>::new(new_packed)?;
        let mut new_coefficients = Slots::<T>::new(new_coefficients)?;
        provide(e, |exec, mut work| {
            let parts = [
                packed.plan_slice::<T>()?,
                coefficients.plan_slice::<T>()?,
                block.plan_slice::<T>()?,
            ];
            work.count_packed(packed.copies() + coefficients.copies() + block.copies());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [packed_copy, coefficients_copy, block_copy], workspace| {
                    householder::append_into(
                        Provider::HouseholderQrAppend,
                        shape,
                        batch,
                        packed.slice::<T>(packed_copy, exec)?,
                        coefficients.slice::<T>(coefficients_copy, exec)?,
                        block.slice::<T>(block_copy, exec)?,
                        new_packed.slots(),
                        new_coefficients.slots(),
                        workspace,
                        exec,
                    )?;
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe {
            new_packed.finish();
            new_coefficients.finish();
        }
        Ok(())
    }
}

impl Op for Append {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [packed, coefficients, block] = x else {
            return Err(Error::Shape);
        };
        let [m, n, _] = state(cx, packed, coefficients)?;
        let more = block_columns(cx, packed, block, m)?;
        let n = cx.add(n, more)?;
        let k = min_extent(cx, m, n)?;
        push_state(packed, [m, n, k], y);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

/// `(packed, coefficients) -> r`.
#[derive(Debug)]
struct R {
    gauge: QrGauge,
}

impl Kernel for R {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([packed, _], [r]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut packed = Source::new(packed)?;
        let (rows, cols, batch) = packed.matrices()?;
        let positive = self.gauge == QrGauge::PositiveDiagonal;
        let mut r = Slots::<T>::new(r)?;
        provide(e, |exec, mut work| {
            let copied = packed.plan_slice::<T>()?;
            work.count_packed(packed.copies());
            let ([copied], _) = scratch(&mut work, [copied], 0)?;
            let packed = packed.slice::<T>(copied, exec)?;
            let op = Provider::HouseholderQrR;
            householder::extract_r_into(op, rows, cols, batch, packed, positive, r.slots(), exec)
                .map_err(failed)
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { r.finish() };
        Ok(())
    }
}

impl Op for R {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [packed, coefficients] = x else {
            return Err(Error::Shape);
        };
        let [_, n, k] = state(cx, packed, coefficients)?;
        push_matrix(y, packed, k, n);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

/// `(packed, coefficients) -> q[:, start..end]`.
#[derive(Debug)]
struct QColumns {
    start: usize,
    end: usize,
    gauge: QrGauge,
}

impl Kernel for QColumns {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([packed, coefficients], [q]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut packed = Source::new(packed)?;
        let mut coefficients = Source::new(coefficients)?;
        let (rows, cols, batch) = packed.matrices()?;
        let mut q = Slots::<T>::new(q)?;
        provide(e, |exec, mut work| {
            let parts = [packed.plan_slice::<T>()?, coefficients.plan_slice::<T>()?];
            work.count_packed(packed.copies() + coefficients.copies());
            let columns = self.start..self.end;
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [packed_copy, coefficients_copy], workspace| {
                    householder::q_columns_into(
                        Provider::HouseholderQrQColumns,
                        rows,
                        cols,
                        columns.clone(),
                        batch,
                        packed.slice::<T>(packed_copy, exec)?,
                        coefficients.slice::<T>(coefficients_copy, exec)?,
                        self.gauge == QrGauge::PositiveDiagonal,
                        q.slots(),
                        workspace,
                        exec,
                    )?;
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { q.finish() };
        Ok(())
    }
}

impl Op for QColumns {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [packed, coefficients] = x else {
            return Err(Error::Shape);
        };
        let [m, ..] = state(cx, packed, coefficients)?;
        cx.at_least(m, Dim::new(self.end))?;
        let columns = cx.sub(Dim::new(self.end), Dim::new(self.start))?;
        push_matrix(y, packed, m, columns);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

/// `(packed, coefficients, block) -> q block`.
#[derive(Debug)]
struct ApplyQ {
    gauge: QrGauge,
}

impl Kernel for ApplyQ {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([packed, coefficients, block], [product]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut packed = Source::new(packed)?;
        let mut coefficients = Source::new(coefficients)?;
        let mut block = Source::new(block)?;
        let (rows, cols, batch) = packed.matrices()?;
        let (_, width, _) = block.matrices()?;
        let mut product = Slots::<T>::new(product)?;
        provide(e, |exec, mut work| {
            let parts = [
                packed.plan_slice::<T>()?,
                coefficients.plan_slice::<T>()?,
                block.plan_slice::<T>()?,
            ];
            work.count_packed(packed.copies() + coefficients.copies() + block.copies());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [packed_copy, coefficients_copy, block_copy], workspace| {
                    householder::apply_q_left_into(
                        Provider::HouseholderQrApplyQLeft,
                        rows,
                        cols,
                        width,
                        batch,
                        packed.slice::<T>(packed_copy, exec)?,
                        coefficients.slice::<T>(coefficients_copy, exec)?,
                        block.slice::<T>(block_copy, exec)?,
                        self.gauge == QrGauge::PositiveDiagonal,
                        product.slots(),
                        workspace,
                        exec,
                    )?;
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { product.finish() };
        Ok(())
    }
}

impl Op for ApplyQ {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [packed, coefficients, block] = x else {
            return Err(Error::Shape);
        };
        let [m, _, k] = state(cx, packed, coefficients)?;
        let width = block_columns(cx, packed, block, k)?;
        push_matrix(y, packed, m, width);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

#[cfg(test)]
mod tests;
