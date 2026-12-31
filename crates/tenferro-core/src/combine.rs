//! The shared update `y = alpha * x + beta * y` (K4).

use std::ops::{Add, Mul};

use num_complex::{Complex32, Complex64};
use num_traits::{One, Zero};
use strided_basic::{CopyPlan, Exec, UpdatePlan};

use crate::{
    engine::EngineTarget,
    error::Error,
    op::{Call, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Coeff, Target, TargetMeta, TargetMode},
    tensor::{with_element, DType, Element, TensorError, View},
};

/// Copies its operand into the output, scaled and accumulated as the target
/// mode says.
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::{Device, Engine}, op::{run_into_with_modes, Combine}};
/// use tenferro_core::{target::{Coeff, TargetMode}, tensor::Tensor};
/// struct Host;
/// impl Device for Host {}
/// let x = Tensor::new([2], &[1.0, 2.0])?;
/// let mut y = Tensor::new([2], &[10.0, 20.0])?.into_dyn();
/// let mode = TargetMode::Combine { alpha: Coeff::real(3.0), beta: Coeff::real(1.0) };
/// run_into_with_modes(&Combine, &mut Engine::new(Host), [&x], std::slice::from_mut(&mut y), &[mode])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[13.0, 26.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Combine;

impl Op for Combine {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else { return Err(Error::Shape) };
        y.push(x.clone());
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        let native = y.iter().all(|y| match (y.meta.dtype, y.mode) {
            (DType::External(_), _) => false,
            (_, TargetMode::Overwrite) => true,
            (dtype, TargetMode::Combine { .. }) => {
                matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
            }
        });
        if native && target.can_combine() {
            Support::Native
        } else {
            Support::Unsupported
        }
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (e, x, y) = call.open(self)?;
        let ([Operand::Read { view, conj }], [y]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mode = y.mode();
        e.0.combine(*view, *conj, y, mode)
    }
}

/// An element type with the arithmetic of `Combine`.
trait Arithmetic: Element + Add<Output = Self> + Mul<Output = Self> + Zero + One + PartialEq {
    fn coefficient(value: Coeff) -> Self;
}

macro_rules! arithmetic {
    ($($t:ty => $coefficient:expr;)*) => {$(
        impl Arithmetic for $t {
            fn coefficient(value: Coeff) -> Self { $coefficient(value) }
        }
    )*};
}
arithmetic! {
    f32 => |c: Coeff| c.re as f32;
    f64 => |c: Coeff| c.re;
    Complex32 => |c: Coeff| Complex32::new(c.re as f32, c.im as f32);
    Complex64 => |c: Coeff| Complex64::new(c.re, c.im);
}

/// The source element load, conjugated when the operand says so.
#[inline]
fn load<T: Element>(conj: bool) -> impl Fn(T) -> T + Send + Sync {
    move |value| if conj { value.conjugate() } else { value }
}

pub(crate) fn host(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    mode: TargetMode,
    exec: Exec<'_>,
) -> Result<(), Error> {
    match mode {
        TargetMode::Overwrite => match y.dtype() {
            DType::F32 => overwrite::<f32>(x, conj, y, exec),
            DType::F64 => overwrite::<f64>(x, conj, y, exec),
            DType::C32 => overwrite::<Complex32>(x, conj, y, exec),
            DType::C64 => overwrite::<Complex64>(x, conj, y, exec),
            _ => with_element!(y.dtype(), T => copy::<T>(x, y, exec), _ => Err(Error::Unsupported)),
        },
        TargetMode::Combine { alpha, beta } => match y.dtype() {
            DType::F32 => scaled::<f32>(x, conj, y, alpha, beta, exec),
            DType::F64 => scaled::<f64>(x, conj, y, alpha, beta, exec),
            DType::C32 => scaled::<Complex32>(x, conj, y, alpha, beta, exec),
            DType::C64 => scaled::<Complex64>(x, conj, y, alpha, beta, exec),
            _ => Err(Error::Unsupported),
        },
    }
}

/// An overwrite of a type with the arithmetic of `Combine`, conjugated through
/// `UpdatePlan` and otherwise a plain `CopyPlan`.
fn overwrite<T: Arithmetic>(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if x.layout().dims() != y.layout().dims() {
        return Err(Error::Shape);
    }
    if !conj {
        return copy::<T>(x, y, exec);
    }
    let plan = UpdatePlan::compile(
        y.layout().dims(),
        y.layout().strides(),
        x.layout().strides(),
    )
    .map_err(TensorError::from)?;
    let x_guard = x.map()?;
    let src = x_guard.host::<T>()?;
    let f = load(true);
    let alpha = T::one();
    if y.is_fresh() {
        let mut guard = y.acquire_fresh::<T>()?;
        {
            let mut dst = guard.raw_mut()?;
            plan.execute_uninit(&mut dst, &src, alpha, f, exec)
                .map_err(TensorError::from)?;
        }
        // SAFETY (K2): the plan wrote every logical element.
        unsafe { guard.finish() };
    } else {
        let mut guard = y.acquire_mut::<T>()?;
        {
            let mut dst = guard.raw_mut()?;
            plan.execute(&mut dst, &src, alpha, T::zero(), f, exec)
                .map_err(TensorError::from)?;
        }
        // SAFETY (K2): the plan updated every logical element.
        unsafe { guard.finish() };
    }
    Ok(())
}

/// A plain copy for types without the arithmetic of `Combine`.
fn copy<T: Element>(x: View<'_>, y: &mut Target<'_>, exec: Exec<'_>) -> Result<(), Error> {
    if x.layout().dims() != y.layout().dims() {
        return Err(Error::Shape);
    }
    let plan = CopyPlan::compile(
        y.layout().dims(),
        y.layout().strides(),
        x.layout().strides(),
    )
    .map_err(TensorError::from)?;
    let x_guard = x.map()?;
    let src = x_guard.host::<T>()?;
    if y.is_fresh() {
        let mut guard = y.acquire_fresh::<T>()?;
        {
            let mut dst = guard.raw_mut()?;
            plan.execute_uninit(&mut dst, &src, exec)
                .map_err(TensorError::from)?;
        }
        // SAFETY (K2): the plan wrote every logical element.
        unsafe { guard.finish() };
    } else {
        let mut guard = y.acquire_mut::<T>()?;
        {
            let mut dst = guard.raw_mut()?;
            plan.execute(&mut dst, &src, exec)
                .map_err(TensorError::from)?;
        }
        // SAFETY (K2): the plan updated every logical element.
        unsafe { guard.finish() };
    }
    Ok(())
}

/// `UpdatePlan` replays `beta == 0` write-only, so a NaN there never survives
/// (K4). For `beta == 0` and `alpha == 1` it skips the multiplication by
/// `alpha`; see the PR note on non-finite complex values.
fn scaled<T: Arithmetic>(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    alpha: Coeff,
    beta: Coeff,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if x.layout().dims() != y.layout().dims() {
        return Err(Error::Shape);
    }
    let plan = UpdatePlan::compile(
        y.layout().dims(),
        y.layout().strides(),
        x.layout().strides(),
    )
    .map_err(TensorError::from)?;
    let alpha = T::coefficient(alpha);
    let beta = T::coefficient(beta);
    let x_guard = x.map()?;
    let src = x_guard.host::<T>()?;
    let mut guard = y.acquire_mut::<T>()?;
    {
        let mut dst = guard.raw_mut()?;
        plan.execute(&mut dst, &src, alpha, beta, load(conj), exec)
            .map_err(TensorError::from)?;
    }
    // SAFETY (K2): the plan updated every logical element.
    unsafe { guard.finish() };
    Ok(())
}
