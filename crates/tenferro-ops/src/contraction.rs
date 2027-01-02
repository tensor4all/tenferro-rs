//! Contraction operations: `dot_general` and rank-2 `matmul`.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use cpueinsum::tcontract::api::{
    DType as ContractDType, DotGeneral as ContractDotGeneral, LayoutSpec, OperandSpec, Problem,
};
use cpueinsum::tcontract::{FaerLimit, PlanConfig};
use cpueinsum::{BinaryPlan, SliceAccumulationSource};
use num_complex::{Complex32, Complex64};

use crate::host::{read, with_host_exec};
use tenferro_core::{
    engine::{EngineTarget, Execution, Placement, PlanKey},
    layout::Layout,
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Shapes, Support},
    target::{Coeff, Target, TargetMeta, TargetMode},
    tensor::{DType, Element, View},
};
use tenferro_cpu::one_route::CpuExt;

/// Axis configuration of a `dot_general` contraction.
///
/// The output layout is `[lhs_free..., rhs_free..., batch...]`: batch axes
/// come last, and free axes keep their input order. Contracting and batch
/// lists must have the same length on both sides, contain no repeated axis and
/// be disjoint.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::DotGeneral;
/// let op = DotGeneral::new(&[1], &[0], &[], &[]);
/// assert_eq!(op.lhs_contracting_dims, [1]);
/// assert_eq!(op.rhs_contracting_dims, [0]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DotGeneral {
    /// Contracted axes of the left operand.
    pub lhs_contracting_dims: Vec<usize>,
    /// Contracted axes of the right operand, paired with the left list.
    pub rhs_contracting_dims: Vec<usize>,
    /// Batch axes of the left operand.
    pub lhs_batch_dims: Vec<usize>,
    /// Batch axes of the right operand, paired with the left list.
    pub rhs_batch_dims: Vec<usize>,
}

impl DotGeneral {
    /// Builds a contraction configuration from axis lists.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::DotGeneral;
    /// let op = DotGeneral::new(&[2], &[1], &[0], &[0]);
    /// assert_eq!(op.lhs_batch_dims, [0]);
    /// ```
    pub fn new(
        lhs_contracting_dims: &[usize],
        rhs_contracting_dims: &[usize],
        lhs_batch_dims: &[usize],
        rhs_batch_dims: &[usize],
    ) -> Self {
        Self {
            lhs_contracting_dims: lhs_contracting_dims.to_vec(),
            rhs_contracting_dims: rhs_contracting_dims.to_vec(),
            lhs_batch_dims: lhs_batch_dims.to_vec(),
            rhs_batch_dims: rhs_batch_dims.to_vec(),
        }
    }
}

/// Rank-2 matrix product: `dot_general` contracting `lhs[1]` with `rhs[0]`.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_core::tensor::Tensor;
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::MatMul;
///
/// let a = Tensor::new([2, 2], &[1.0_f64, 3.0, 2.0, 4.0])?;
/// let b = Tensor::new([2, 2], &[1.0_f64, 0.0, 0.0, 1.0])?;
/// let c = apply(&MatMul, &mut serial(), [&a, &b])?;
/// assert_eq!(c.map()?.host::<f64>()?.data(), &[1.0, 3.0, 2.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatMul;

#[derive(Clone, Copy)]
struct Axes<'a> {
    lhs_contracting: &'a [usize],
    rhs_contracting: &'a [usize],
    lhs_batch: &'a [usize],
    rhs_batch: &'a [usize],
}

impl DotGeneral {
    fn axes(&self) -> Axes<'_> {
        Axes {
            lhs_contracting: &self.lhs_contracting_dims,
            rhs_contracting: &self.rhs_contracting_dims,
            lhs_batch: &self.lhs_batch_dims,
            rhs_batch: &self.rhs_batch_dims,
        }
    }
}

const MATMUL_AXES: Axes<'static> = Axes {
    lhs_contracting: &[1],
    rhs_contracting: &[0],
    lhs_batch: &[],
    rhs_batch: &[],
};

#[inline]
fn contract_dtype(dtype: DType) -> Result<ContractDType, Error> {
    match dtype {
        DType::F32 => Ok(ContractDType::F32),
        DType::F64 => Ok(ContractDType::F64),
        DType::C32 => Ok(ContractDType::C32),
        DType::C64 => Ok(ContractDType::C64),
        _ => Err(Error::Unsupported),
    }
}

fn validate_axis_group(axes: &[usize], rank: usize) -> Result<(), Error> {
    for (position, &axis) in axes.iter().enumerate() {
        if axis >= rank || axes[..position].contains(&axis) {
            return Err(Error::Shape);
        }
    }
    Ok(())
}

fn validate_axes(axes: &Axes<'_>, lhs_rank: usize, rhs_rank: usize) -> Result<(), Error> {
    if axes.lhs_contracting.len() != axes.rhs_contracting.len()
        || axes.lhs_batch.len() != axes.rhs_batch.len()
    {
        return Err(Error::Shape);
    }
    validate_axis_group(axes.lhs_contracting, lhs_rank)?;
    validate_axis_group(axes.rhs_contracting, rhs_rank)?;
    validate_axis_group(axes.lhs_batch, lhs_rank)?;
    validate_axis_group(axes.rhs_batch, rhs_rank)?;
    if axes
        .lhs_contracting
        .iter()
        .any(|axis| axes.lhs_batch.contains(axis))
        || axes
            .rhs_contracting
            .iter()
            .any(|axis| axes.rhs_batch.contains(axis))
    {
        return Err(Error::Shape);
    }
    Ok(())
}

fn infer_dot(cx: &mut Shapes, x: &[Meta], y: &mut Metas, axes: &Axes<'_>) -> Result<(), Error> {
    let [lhs, rhs] = x else {
        return Err(Error::Shape);
    };
    if contract_dtype(lhs.dtype).is_err() || rhs.dtype != lhs.dtype {
        return Err(Error::Unsupported);
    }
    validate_axes(axes, lhs.dims.len(), rhs.dims.len())?;
    for (&l, &r) in axes
        .lhs_contracting
        .iter()
        .zip(axes.rhs_contracting)
        .chain(axes.lhs_batch.iter().zip(axes.rhs_batch))
    {
        cx.same(lhs.dims[l], rhs.dims[r])?;
    }
    let out_rank =
        lhs.dims.len() + rhs.dims.len() - 2 * axes.lhs_contracting.len() - axes.lhs_batch.len();
    if out_rank <= 8 {
        let mut out = [Dim::new(0); 8];
        let mut len = 0;
        for (axis, &dim) in lhs.dims.iter().enumerate() {
            if !axes.lhs_contracting.contains(&axis) && !axes.lhs_batch.contains(&axis) {
                out[len] = dim;
                len += 1;
            }
        }
        for (axis, &dim) in rhs.dims.iter().enumerate() {
            if !axes.rhs_contracting.contains(&axis) && !axes.rhs_batch.contains(&axis) {
                out[len] = dim;
                len += 1;
            }
        }
        for &axis in axes.lhs_batch {
            out[len] = lhs.dims[axis];
            len += 1;
        }
        y.push(Meta::new(lhs.dtype, Dims::from(&out[..len])));
    } else {
        let mut dims = Vec::with_capacity(out_rank);
        for (axis, &dim) in lhs.dims.iter().enumerate() {
            if !axes.lhs_contracting.contains(&axis) && !axes.lhs_batch.contains(&axis) {
                dims.push(dim);
            }
        }
        for (axis, &dim) in rhs.dims.iter().enumerate() {
            if !axes.rhs_contracting.contains(&axis) && !axes.rhs_batch.contains(&axis) {
                dims.push(dim);
            }
        }
        for &axis in axes.lhs_batch {
            dims.push(lhs.dims[axis]);
        }
        y.push(Meta::new(lhs.dtype, Dims::from(&dims[..])));
    }
    Ok(())
}

#[inline]
fn contraction_support(target: &EngineTarget, x: &[Meta], y: &[TargetMeta<'_>]) -> Support {
    if !target.is_host() || x.len() != 2 || y.len() != 1 {
        return Support::Unsupported;
    }
    if contract_dtype(x[0].dtype).is_err()
        || x[1].dtype != x[0].dtype
        || y[0].meta.dtype != x[0].dtype
    {
        return Support::Unsupported;
    }
    if y.iter().all(|meta| meta.placement == Placement::Host) {
        Support::Native
    } else {
        Support::Unsupported
    }
}

fn contraction_depth(x: &[Meta], axes: Axes<'_>) -> Option<usize> {
    let [lhs, _rhs] = x else {
        return None;
    };
    let mut depth = 1usize;
    for &axis in axes.lhs_contracting {
        depth = depth.saturating_mul(lhs.dims.get(axis)?.concrete()?);
    }
    Some(depth)
}

impl Op for DotGeneral {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        infer_dot(cx, x, y, &self.axes())
    }

    fn support(&self, target: &EngineTarget, x: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        contraction_support(target, x, y)
    }

    fn first_touch_depth(&self, x: &[Meta]) -> Option<usize> {
        contraction_depth(x, self.axes())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_contraction(self, self.axes(), call)
    }
}

impl Op for MatMul {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [lhs, rhs] = x else {
            return Err(Error::Shape);
        };
        if lhs.dims.len() != 2 || rhs.dims.len() != 2 {
            return Err(Error::Shape);
        }
        if contract_dtype(lhs.dtype).is_err() || rhs.dtype != lhs.dtype {
            return Err(Error::Unsupported);
        }
        cx.same(lhs.dims[1], rhs.dims[0])?;
        y.push(Meta::new(
            lhs.dtype,
            Dims::from(&[lhs.dims[0], rhs.dims[1]][..]),
        ));
        Ok(())
    }

    #[inline]
    fn support(&self, target: &EngineTarget, x: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        contraction_support(target, x, y)
    }

    fn first_touch_depth(&self, x: &[Meta]) -> Option<usize> {
        contraction_depth(x, MATMUL_AXES)
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_contraction(self, MATMUL_AXES, call)
    }
}

/// Compact 32-byte plan key for contiguous rank-2 matrix products
/// (`lhs[m, k] * rhs[k, n] -> out[m, n]`, column-major, span-relative offset 0).
///
/// Every non-contiguous, higher-rank, batched, or non-standard-axis contraction
/// stays on the general [`ContractionKey`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MatMulKey {
    m: usize,
    k: usize,
    n: usize,
    /// Packed `(budget << 4) | (lhs_conj << 3) | (rhs_conj << 2) | dtype_bits`.
    meta: usize,
}

const _: () = assert!(std::mem::size_of::<MatMulKey>() <= 40);

impl MatMulKey {
    const MAX_BUDGET: usize = usize::MAX >> 4;

    #[inline]
    fn new(
        m: usize,
        k: usize,
        n: usize,
        budget: usize,
        dtype: ContractDType,
        lhs_conj: bool,
        rhs_conj: bool,
    ) -> Option<Self> {
        if budget > Self::MAX_BUDGET {
            return None;
        }
        let dtype_bits = match dtype {
            ContractDType::F32 => 0usize,
            ContractDType::F64 => 1usize,
            ContractDType::C32 => 2usize,
            ContractDType::C64 => 3usize,
        };
        let meta = (budget << 4)
            | (usize::from(lhs_conj) << 3)
            | (usize::from(rhs_conj) << 2)
            | dtype_bits;
        Some(Self { m, k, n, meta })
    }

    fn budget(self) -> usize {
        self.meta >> 4
    }

    fn lhs_conj(self) -> bool {
        (self.meta & 0b1000) != 0
    }

    fn rhs_conj(self) -> bool {
        (self.meta & 0b0100) != 0
    }

    fn dtype(self) -> ContractDType {
        match self.meta & 0b11 {
            0 => ContractDType::F32,
            1 => ContractDType::F64,
            2 => ContractDType::C32,
            _ => ContractDType::C64,
        }
    }
}

fn compact_2d_operand(rows: usize, cols: usize, conj: bool) -> Result<OperandSpec, Error> {
    let layout =
        LayoutSpec::new(&[rows, cols], &[1, rows as isize], 0).map_err(|_| Error::Unsupported)?;
    let mut spec = OperandSpec::new(layout);
    if conj {
        spec = spec.conj();
    }
    Ok(spec)
}

#[cold]
#[inline(never)]
fn make_compact_matmul_plan<T: ContractionElem>(
    key: MatMulKey,
) -> Result<Arc<BinaryPlan<T>>, Error> {
    let lhs = compact_2d_operand(key.m, key.k, key.lhs_conj())?;
    let rhs = compact_2d_operand(key.k, key.n, key.rhs_conj())?;
    let out = compact_2d_operand(key.m, key.n, false)?;
    let dot = ContractDotGeneral::new(&[1], &[0], &[], &[]);
    let problem = Problem::from_dot_general(key.dtype(), lhs, rhs, out, &dot).map_err(|error| {
        if error.is_unsupported() {
            Error::Unsupported
        } else {
            Error::Shape
        }
    })?;
    let plan = BinaryPlan::<T>::new(&problem, &plan_config(key.budget()))
        .map_err(|_| Error::Unsupported)?;
    Ok(Arc::new(plan))
}

#[inline]
fn is_matmul_axes(axes: Axes<'_>) -> bool {
    axes.lhs_contracting == [1]
        && axes.rhs_contracting == [0]
        && axes.lhs_batch.is_empty()
        && axes.rhs_batch.is_empty()
}

#[inline]
fn compact_matmul_key(
    dtype: ContractDType,
    lhs: (&View<'_>, bool),
    rhs: (&View<'_>, bool),
    out: &Layout,
    axes: Axes<'_>,
    budget: usize,
) -> Option<MatMulKey> {
    if !is_matmul_axes(axes) {
        return None;
    }
    let lhs_layout = lhs.0.layout();
    let rhs_layout = rhs.0.layout();
    if !(lhs_layout.is_contiguous() && rhs_layout.is_contiguous() && out.is_contiguous()) {
        return None;
    }
    let ([m, k], [k2, n], [om, on]) = (lhs_layout.dims(), rhs_layout.dims(), out.dims()) else {
        return None;
    };
    if *k != *k2 || *om != *m || *on != *n {
        return None;
    }
    debug_assert_eq!(out.offset() - out.span().start as isize, 0);
    MatMulKey::new(*m, *k, *n, budget, dtype, lhs.1, rhs.1)
}

#[derive(Clone)]
enum KeyBuf<T: Copy + Default, const N: usize> {
    Inline { len: u8, data: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> KeyBuf<T, N> {
    fn from_slice(values: &[T]) -> Self {
        if values.len() <= N {
            let mut data = [T::default(); N];
            data[..values.len()].copy_from_slice(values);
            Self::Inline {
                len: values.len() as u8,
                data,
            }
        } else {
            Self::Heap(values.to_vec())
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, data } => &data[..*len as usize],
            Self::Heap(values) => values,
        }
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PartialEq for KeyBuf<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Default + Eq, const N: usize> Eq for KeyBuf<T, N> {}

impl<T: Copy + Default + Hash, const N: usize> Hash for KeyBuf<T, N> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct LayoutKey {
    dims: KeyBuf<usize, 4>,
    strides: KeyBuf<isize, 4>,
    offset: isize,
}

impl LayoutKey {
    fn of_view(view: &View<'_>) -> Self {
        Self::of_layout(view.layout())
    }

    fn of_layout(layout: &Layout) -> Self {
        Self {
            dims: KeyBuf::from_slice(layout.dims()),
            strides: KeyBuf::from_slice(layout.strides()),
            // Host guards expose the span the layout reaches, not the backing
            // allocation, so the plan addresses the same coordinates.
            offset: layout.offset() - layout.span().start as isize,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ContractionKey {
    dtype: ContractDType,
    lhs: LayoutKey,
    rhs: LayoutKey,
    out: LayoutKey,
    lhs_conj: bool,
    rhs_conj: bool,
    lhs_contracting: KeyBuf<usize, 2>,
    rhs_contracting: KeyBuf<usize, 2>,
    lhs_batch: KeyBuf<usize, 2>,
    rhs_batch: KeyBuf<usize, 2>,
    budget: usize,
}

impl ContractionKey {
    fn new(
        dtype: ContractDType,
        lhs: (&View<'_>, bool),
        rhs: (&View<'_>, bool),
        out: &Layout,
        axes: Axes<'_>,
        budget: usize,
    ) -> Self {
        Self {
            dtype,
            lhs: LayoutKey::of_view(lhs.0),
            rhs: LayoutKey::of_view(rhs.0),
            out: LayoutKey::of_layout(out),
            lhs_conj: lhs.1,
            rhs_conj: rhs.1,
            lhs_contracting: KeyBuf::from_slice(axes.lhs_contracting),
            rhs_contracting: KeyBuf::from_slice(axes.rhs_contracting),
            lhs_batch: KeyBuf::from_slice(axes.lhs_batch),
            rhs_batch: KeyBuf::from_slice(axes.rhs_batch),
            budget,
        }
    }
}

fn plan_config(budget: usize) -> PlanConfig {
    let mut config = PlanConfig::default();
    if budget == 1 {
        // A budget-one token uses the faer route where it applies; see
        // PERFORMANCE_TIPS.md, "Faer Integration".
        config.faer_limit = FaerLimit::NONE;
    }
    config
}

fn layout_spec(layout: &Layout) -> Result<LayoutSpec, Error> {
    let offset = layout.offset() - layout.span().start as isize;
    LayoutSpec::new(layout.dims(), layout.strides(), offset).map_err(|_| Error::Unsupported)
}

#[allow(clippy::too_many_arguments)]
fn build_general_problem(
    dtype: ContractDType,
    lhs_layout: &Layout,
    lhs_conj: bool,
    rhs_layout: &Layout,
    rhs_conj: bool,
    out_layout: &Layout,
    axes: Axes<'_>,
) -> Result<Problem, Error> {
    let mut lhs = OperandSpec::new(layout_spec(lhs_layout)?);
    if lhs_conj {
        lhs = lhs.conj();
    }
    let mut rhs = OperandSpec::new(layout_spec(rhs_layout)?);
    if rhs_conj {
        rhs = rhs.conj();
    }
    let out = OperandSpec::new(layout_spec(out_layout)?);
    let dot = ContractDotGeneral::new(
        axes.lhs_contracting,
        axes.rhs_contracting,
        axes.lhs_batch,
        axes.rhs_batch,
    );
    Problem::from_dot_general(dtype, lhs, rhs, out, &dot).map_err(|error| {
        if error.is_unsupported() {
            Error::Unsupported
        } else {
            Error::Shape
        }
    })
}

trait ContractionElem: Element + cpueinsum::Scalar {
    fn coefficient(value: Coeff) -> Self;
}

macro_rules! contraction_real {
    ($ty:ty) => {
        impl ContractionElem for $ty {
            #[inline]
            fn coefficient(value: Coeff) -> Self {
                value.re as $ty
            }
        }
    };
}

contraction_real!(f32);
contraction_real!(f64);

macro_rules! contraction_complex {
    ($ty:ty, $part:ty) => {
        impl ContractionElem for $ty {
            #[inline]
            fn coefficient(value: Coeff) -> Self {
                Self::new(value.re as $part, value.im as $part)
            }
        }
    };
}

contraction_complex!(Complex32, f32);
contraction_complex!(Complex64, f64);

#[inline]
fn run_contraction<O: Op>(op: &O, axes: Axes<'_>, call: Call<'_>) -> Result<(), Error> {
    let (mut e, x, y) = call.open(op)?;
    let ([lhs, rhs], [target]) = (x, y) else {
        return Err(Error::Shape);
    };
    let (lhs_view, lhs_conj) = read(*lhs)?;
    let (rhs_view, rhs_conj) = read(*rhs)?;
    let dtype = contract_dtype(lhs_view.dtype())?;
    if rhs_view.dtype() != lhs_view.dtype() || target.dtype() != lhs_view.dtype() {
        return Err(Error::Unsupported);
    }
    let budget = e.cpu().map_or(1, |cpu| cpu.threads());
    if let Some(key) = compact_matmul_key(
        dtype,
        (&lhs_view, lhs_conj),
        (&rhs_view, rhs_conj),
        target.layout(),
        axes,
        budget,
    ) {
        crate::path_counters::record_matmul_compact_key();
        return match dtype {
            ContractDType::F32 => run_compact_typed::<f32>(&mut e, key, lhs_view, rhs_view, target),
            ContractDType::F64 => run_compact_typed::<f64>(&mut e, key, lhs_view, rhs_view, target),
            ContractDType::C32 => {
                run_compact_typed::<Complex32>(&mut e, key, lhs_view, rhs_view, target)
            }
            ContractDType::C64 => {
                run_compact_typed::<Complex64>(&mut e, key, lhs_view, rhs_view, target)
            }
        };
    }
    crate::path_counters::record_contraction_general_key();
    run_general_contraction(
        &mut e, dtype, lhs_view, lhs_conj, rhs_view, rhs_conj, target, axes, budget,
    )
}

#[inline]
fn run_compact_typed<T: ContractionElem>(
    e: &mut Execution<'_>,
    key: MatMulKey,
    lhs: View<'_>,
    rhs: View<'_>,
    target: &mut Target<'_>,
) -> Result<(), Error> {
    if key.budget() == 1 {
        let (plan, _) = e.plan_with_workspace(key, || make_compact_matmul_plan::<T>(key))?;
        let mut exec = cpueinsum::Exec::serial();
        return execute_typed(&plan, &mut exec, lhs, rhs, target, 0);
    }
    run_parallel(
        e,
        key,
        || make_compact_matmul_plan::<T>(key),
        lhs,
        rhs,
        target,
        0,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_general_contraction(
    e: &mut Execution<'_>,
    dtype: ContractDType,
    lhs_view: View<'_>,
    lhs_conj: bool,
    rhs_view: View<'_>,
    rhs_conj: bool,
    target: &mut Target<'_>,
    axes: Axes<'_>,
    budget: usize,
) -> Result<(), Error> {
    match dtype {
        ContractDType::F32 => run_general_typed::<f32>(
            e, dtype, lhs_view, lhs_conj, rhs_view, rhs_conj, target, axes, budget,
        ),
        ContractDType::F64 => run_general_typed::<f64>(
            e, dtype, lhs_view, lhs_conj, rhs_view, rhs_conj, target, axes, budget,
        ),
        ContractDType::C32 => run_general_typed::<Complex32>(
            e, dtype, lhs_view, lhs_conj, rhs_view, rhs_conj, target, axes, budget,
        ),
        ContractDType::C64 => run_general_typed::<Complex64>(
            e, dtype, lhs_view, lhs_conj, rhs_view, rhs_conj, target, axes, budget,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_general_typed<T: ContractionElem>(
    e: &mut Execution<'_>,
    dtype: ContractDType,
    lhs: View<'_>,
    lhs_conj: bool,
    rhs: View<'_>,
    rhs_conj: bool,
    target: &mut Target<'_>,
    axes: Axes<'_>,
    budget: usize,
) -> Result<(), Error> {
    let key = ContractionKey::new(
        dtype,
        (&lhs, lhs_conj),
        (&rhs, rhs_conj),
        target.layout(),
        axes,
        budget,
    );
    let out_offset = key.out.offset;
    if budget == 1 {
        let (plan, _) = e.plan_with_workspace(key, || {
            let problem = build_general_problem(
                dtype,
                lhs.layout(),
                lhs_conj,
                rhs.layout(),
                rhs_conj,
                target.layout(),
                axes,
            )?;
            let plan = BinaryPlan::<T>::new(&problem, &plan_config(budget))
                .map_err(|_| Error::Unsupported)?;
            Ok(Arc::new(plan))
        })?;
        let mut exec = cpueinsum::Exec::serial();
        return execute_typed(&plan, &mut exec, lhs, rhs, target, out_offset);
    }
    let plan = e.plan(key, || {
        let problem = build_general_problem(
            dtype,
            lhs.layout(),
            lhs_conj,
            rhs.layout(),
            rhs_conj,
            target.layout(),
            axes,
        )?;
        let plan =
            BinaryPlan::<T>::new(&problem, &plan_config(budget)).map_err(|_| Error::Unsupported)?;
        Ok(Arc::new(plan))
    })?;
    with_host_exec(e, |token| {
        let mut exec = cpueinsum::Exec::from_token(token, None, Default::default());
        execute_typed(&plan, &mut exec, lhs, rhs, target, out_offset)
    })
}

#[inline(never)]
fn run_parallel<T: ContractionElem, K: PlanKey>(
    e: &mut Execution<'_>,
    key: K,
    make: impl FnOnce() -> Result<Arc<BinaryPlan<T>>, Error>,
    lhs: View<'_>,
    rhs: View<'_>,
    target: &mut Target<'_>,
    out_offset: isize,
) -> Result<(), Error> {
    let plan = e.plan(key, make)?;
    with_host_exec(e, |token| {
        let mut exec = cpueinsum::Exec::from_token(token, None, Default::default());
        execute_typed(&plan, &mut exec, lhs, rhs, target, out_offset)
    })
}

#[inline]
fn execute_typed<T: ContractionElem>(
    plan: &BinaryPlan<T>,
    exec: &mut cpueinsum::Exec<'_>,
    lhs: View<'_>,
    rhs: View<'_>,
    target: &mut Target<'_>,
    out_offset: isize,
) -> Result<(), Error> {
    let lhs_guard = lhs.map()?;
    let rhs_guard = rhs.map()?;
    let lhs_raw = lhs_guard.host::<T>()?;
    let rhs_raw = rhs_guard.host::<T>()?;
    let a = (lhs_raw.data(), lhs_raw.offset());
    let b = (rhs_raw.data(), rhs_raw.offset());
    let mode = target.mode();
    if target.is_fresh() {
        if mode != TargetMode::Overwrite {
            return Err(Error::Unsupported);
        }
        let mut guard = target.acquire_fresh::<T>()?;
        let outcome = {
            let values = guard.as_mut_slice();
            plan.execute_uninit_slices(
                exec,
                <T as cpueinsum::Scalar>::ONE,
                a,
                b,
                T::default(),
                SliceAccumulationSource::Absent,
                (values, out_offset),
            )
            .map(|_| ())
        };
        match outcome {
            Ok(()) => {
                // SAFETY (K2): the plan wrote every logical element.
                unsafe { guard.finish() };
                Ok(())
            }
            Err(error) => Err(contract_error(error)),
        }
    } else {
        let mut guard = target.acquire_mut::<T>()?;
        let outcome = {
            let values = guard.as_mut_slice();
            match mode {
                TargetMode::Overwrite => plan
                    .execute_slices_accum(
                        exec,
                        <T as cpueinsum::Scalar>::ONE,
                        a,
                        b,
                        T::default(),
                        SliceAccumulationSource::Absent,
                        (values, out_offset),
                    )
                    .map(|_| ()),
                TargetMode::Combine { alpha, beta } => plan
                    .execute_slices_accum(
                        exec,
                        T::coefficient(alpha),
                        a,
                        b,
                        T::coefficient(beta),
                        SliceAccumulationSource::Output,
                        (values, out_offset),
                    )
                    .map(|_| ()),
            }
        };
        match outcome {
            Ok(()) => {
                // SAFETY (K2): the plan wrote every logical element.
                unsafe { guard.finish() };
                Ok(())
            }
            Err(error) => Err(contract_error(error)),
        }
    }
}

fn contract_error(error: cpueinsum::Error) -> Error {
    match &error {
        cpueinsum::Error::Contract { source, .. } if source.is_unsupported() => Error::Unsupported,
        _ => Error::Device(error.to_string()),
    }
}
