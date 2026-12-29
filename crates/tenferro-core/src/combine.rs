//! The shared update `y = alpha * x + beta * y` (K4).

use num_complex::{Complex32, Complex64};

use crate::{
    engine::EngineTarget,
    error::Error,
    op::{Call, Meta, Metas, Op, Operand, Shapes, Support},
    target::{gather, Coeff, Target, TargetMeta, TargetMode},
    tensor::{with_element, DType, Element, TensorError, View},
};

/// Copies its operand into the output, scaled and accumulated as the target
/// mode says.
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
        let (e, x, mut y) = call.open(self)?;
        let ([Operand::Read { view, conj }], [y]) = (x, &mut *y) else {
            return Err(Error::Shape);
        };
        let mode = y.mode();
        e.0.combine(*view, *conj, y, mode)
    }
}

/// An element type with the arithmetic of `Combine`.
trait Arithmetic: Element {
    fn coefficient(value: Coeff) -> Self;
    fn update(alpha: Self, x: Self, beta_y: Option<(Self, Self)>) -> Self;
}

macro_rules! arithmetic {
    ($($t:ty => $coefficient:expr;)*) => {$(
        impl Arithmetic for $t {
            fn coefficient(value: Coeff) -> Self { $coefficient(value) }
            #[inline]
            fn update(alpha: Self, x: Self, beta_y: Option<(Self, Self)>) -> Self {
                match beta_y {
                    Some((beta, y)) => alpha * x + beta * y,
                    None => alpha * x,
                }
            }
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
) -> Result<(), Error> {
    let (alpha, beta) = match mode {
        TargetMode::Combine { alpha, beta } => (alpha, beta),
        TargetMode::Overwrite => {
            return with_element!(y.dtype(), T => copy::<T>(x, conj, y), _ => Err(Error::Unsupported));
        }
    };
    match y.dtype() {
        DType::F32 => scaled::<f32>(x, conj, y, alpha, beta),
        DType::F64 => scaled::<f64>(x, conj, y, alpha, beta),
        DType::C32 => scaled::<Complex32>(x, conj, y, alpha, beta),
        DType::C64 => scaled::<Complex64>(x, conj, y, alpha, beta),
        _ => Err(Error::Unsupported),
    }
}

fn copy<T: Element>(x: View<'_>, conj: bool, y: &mut Target<'_>) -> Result<(), Error> {
    if y.is_fresh() {
        let mut guard = y.acquire_fresh::<T>()?;
        gather(x, conj, guard.as_mut_slice(), |slot, value: T| {
            slot.write(value);
        })?;
        // SAFETY (K2): `gather` wrote every element of the target.
        unsafe { guard.finish() };
        return Ok(());
    }
    zip::<T>(x, conj, y, |x, _| x)
}

/// `beta == 0` never reads old values, so a NaN there does not survive (K4).
fn scaled<T: Arithmetic>(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    alpha: Coeff,
    beta: Coeff,
) -> Result<(), Error> {
    let alpha = T::coefficient(alpha);
    if beta.is_zero() {
        return zip::<T>(x, conj, y, |x, _| T::update(alpha, x, None));
    }
    let beta = T::coefficient(beta);
    zip::<T>(x, conj, y, |x, y| T::update(alpha, x, Some((beta, y))))
}

/// Updates an initialised target from the operand, element by element.
fn zip<T: Element>(
    x: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    f: impl Fn(T, T) -> T,
) -> Result<(), Error> {
    if x.layout().dims() != y.layout().dims() {
        return Err(Error::Shape);
    }
    let guard = x.map()?;
    let source = guard.host::<T>()?;
    let values = source.data();
    let load = |value: T| if conj { value.conjugate() } else { value };
    let y = y.acquire_mut::<T>()?;
    if x.layout().is_contiguous() {
        y.update(|index, old| f(load(values[index]), old));
    } else {
        // Both walks visit the indices in column-major order.
        let start = x.layout().span().map_err(TensorError::from)?.start;
        let mut offsets = x.layout().offsets();
        y.update(|_, old| match offsets.next() {
            Some(offset) => f(load(values[offset - start]), old),
            None => old,
        });
    }
    Ok(())
}
