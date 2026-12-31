//! The shared update `y = alpha * x + beta * y` (K4).

use std::ops::{Add, Mul};

use num_complex::{Complex32, Complex64};
use num_traits::{One, Zero};
use strided_basic::Exec;

use crate::{
    engine::EngineTarget,
    error::Error,
    op::{Call, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Coeff, Source, Target, TargetMeta, TargetMode},
    tensor::{with_element, DType, Element, View},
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

pub(crate) fn host(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    mode: TargetMode,
    exec: Exec<'_>,
) -> Result<(), Error> {
    match mode {
        TargetMode::Overwrite => {
            with_element!(y.dtype(), T => copy::<T>(x, conj, y, exec), _ => Err(Error::Unsupported))
        }
        TargetMode::Combine { alpha, beta } => match y.dtype() {
            DType::F32 => scaled::<f32>(x, conj, y, alpha, beta, exec),
            DType::F64 => scaled::<f64>(x, conj, y, alpha, beta, exec),
            DType::C32 => scaled::<Complex32>(x, conj, y, alpha, beta, exec),
            DType::C64 => scaled::<Complex64>(x, conj, y, alpha, beta, exec),
            _ => Err(Error::Unsupported),
        },
    }
}

fn copy<T: Element>(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let x = Source::<T>::new(x, y.layout().dims())?;
    match (y.is_fresh(), conj) {
        (true, false) => y.acquire_fresh::<T>()?.write_from(x, exec, |x| x),
        (true, true) => y
            .acquire_fresh::<T>()?
            .write_from(x, exec, |x| x.conjugate()),
        (false, false) => y.acquire_mut::<T>()?.update_from(x, exec, |y, x| *y = x),
        (false, true) => y
            .acquire_mut::<T>()?
            .update_from(x, exec, |y, x| *y = x.conjugate()),
    }
}

/// `beta == 0` never reads old values, so a NaN there does not survive (K4).
/// With `alpha == 1` as well there is no multiplication: a factor of one would turn
/// some complex values that are not finite into NaN.
fn scaled<T: Arithmetic>(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    alpha: Coeff,
    beta: Coeff,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if conj {
        combine(x, |x: T| x.conjugate(), y, alpha, beta, exec)
    } else {
        combine(x, |x: T| x, y, alpha, beta, exec)
    }
}

fn combine<T: Arithmetic>(
    x: View<'_>,
    load: impl Fn(T) -> T + Send + Sync,
    y: &mut Target<'_>,
    alpha: Coeff,
    beta: Coeff,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let x = Source::<T>::new(x, y.layout().dims())?;
    let (alpha, beta) = (T::coefficient(alpha), T::coefficient(beta));
    let y = y.acquire_mut::<T>()?;
    if !beta.is_zero() {
        y.update_from(x, exec, |y, x| *y = alpha * load(x) + beta * *y)
    } else if alpha.is_one() {
        y.update_from(x, exec, |y, x| *y = load(x))
    } else {
        y.update_from(x, exec, |y, x| *y = alpha * load(x))
    }
}
