//! Stage 1 complex FFT for the validated route: on the host, and with the
//! feature `cuda` on a CUDA engine.
//!
//! ```
//! use num_complex::Complex64;
//! use tenferro_core::{op::apply, tensor::Tensor};
//! use tenferro_one_route_fft::{C2c, Direction, Normalisation};
//!
//! let op = C2c {
//!     axis: 0,
//!     direction: Direction::Forward,
//!     normalisation: Normalisation::Backward,
//! };
//! let x = Tensor::new([2], &[Complex64::new(3.0, 0.0), Complex64::new(1.0, 0.0)])?;
//! let y = apply(&op, &mut tenferro_cpu::one_route::serial(), [&x])?;
//! let y = y.map()?;
//! assert_eq!(y.host::<Complex64>()?.data()[1], Complex64::new(2.0, 0.0));
//! # Ok::<(), tenferro_core::op::Error>(())
//! ```

#[cfg(feature = "cuda")]
pub mod cuda;

use num_complex::Complex;
use rustfft::{Fft, FftDirection, FftNum, FftPlanner};
use std::sync::Arc;
use tenferro_core::{
    engine::{EngineTarget, Execution, Workspace},
    op::{Alias, AliasKind, Call, Dim, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::{DType, Element, View},
};
use tenferro_cpu::one_route::CpuExt;

/// Sign of the exponent.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_fft::Direction;
/// assert_ne!(Direction::Forward, Direction::Inverse);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Negative exponent.
    Forward,
    /// Positive exponent.
    Inverse,
}

/// Scaling convention for a complex transform.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_fft::{C2c, Direction, Normalisation};
/// let x = Tensor::new([4], &[num_complex::Complex64::new(1.0, 0.0); 4])?.into_dyn();
/// let op = C2c {
///     axis: 0,
///     direction: Direction::Forward,
///     normalisation: Normalisation::Ortho,
/// };
/// let y = apply(&op, &mut tenferro_cpu::one_route::serial(), [&x])?;
/// // The sum is divided by the square root of the length.
/// let sum = y.map()?.host::<num_complex::Complex64>()?.data()[0];
/// assert!((sum.re - 2.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalisation {
    /// Divide the forward transform by its length.
    Forward,
    /// Divide the inverse transform by its length.
    Backward,
    /// Divide both directions by the square root of the length.
    Ortho,
}

/// Complex FFT along one axis.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_fft::{C2c, Direction, Normalisation};
/// let op = C2c {
///     axis: -1,
///     direction: Direction::Forward,
///     normalisation: Normalisation::Backward,
/// };
/// assert_eq!(op.axis, -1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct C2c {
    /// Axis; negative indices count from the end.
    pub axis: isize,
    /// Direction of the transform.
    pub direction: Direction,
    /// Scaling applied to the transform.
    pub normalisation: Normalisation,
}

/// Plans of different precision differ in type, so the key does not name it.
struct Plan<T> {
    fft: Arc<dyn Fft<T>>,
    scratch_len: usize,
    /// For the transform that reads its input from another buffer.
    direct_scratch_len: usize,
}

/// Shortest transform that reads the operand of a caller destination directly.
/// At 64 elements the gain was within the noise on one of two cores.
const DIRECT_LEN: usize = 256;

impl C2c {
    #[inline]
    fn axis(&self, rank: usize) -> Result<usize, Error> {
        let axis = if self.axis < 0 {
            rank.checked_sub(self.axis.unsigned_abs())
        } else {
            Some(self.axis.unsigned_abs())
        };
        match axis {
            Some(axis) if axis < rank => Ok(axis),
            _ => Err(Error::Shape),
        }
    }

    fn scale(&self, n: usize) -> Option<f64> {
        match (self.normalisation, self.direction) {
            (Normalisation::Ortho, _) => Some(1.0 / (n as f64).sqrt()),
            (Normalisation::Forward, Direction::Forward)
            | (Normalisation::Backward, Direction::Inverse) => Some(1.0 / n as f64),
            _ => None,
        }
    }

    #[inline]
    fn on_host(
        &self,
        e: &mut Execution<'_>,
        x: Operand<'_>,
        y: &mut Target<'_>,
    ) -> Result<(), Error> {
        match y.dtype() {
            DType::C32 => self.host::<f32>(e, x, y),
            DType::C64 => self.host::<f64>(e, x, y),
            _ => Err(Error::Unsupported),
        }
    }

    fn host<T: FftNum>(
        &self,
        e: &mut Execution<'_>,
        x: Operand<'_>,
        y: &mut Target<'_>,
    ) -> Result<(), Error>
    where
        Complex<T>: Element,
    {
        let dims = y.layout().dims();
        let axis = self.axis(dims.len())?;
        let n = dims[axis];
        let inner: usize = dims[..axis].iter().product();
        let (plan, mut work) = e.plan_with_workspace((n, self.direction), || {
            let direction = match self.direction {
                Direction::Forward => FftDirection::Forward,
                Direction::Inverse => FftDirection::Inverse,
            };
            let fft = FftPlanner::<T>::new().plan_fft(n, direction);
            let scratch_len = fft.get_inplace_scratch_len();
            let direct_scratch_len = fft.get_immutable_scratch_len();
            Ok(Arc::new(Plan {
                fft,
                scratch_len,
                direct_scratch_len,
            }))
        })?;
        let scale = match self.scale(n) {
            Some(scale) => Some(T::from_f64(scale).ok_or(Error::Unsupported)?),
            None => None,
        };
        if n >= DIRECT_LEN && inner == 1 && !y.is_fresh() && !y.is_donated() {
            if let Operand::Read { view, conj: false } = x {
                if view.layout().is_contiguous() && y.layout().is_compact() {
                    return transform_into(&plan, &mut work, view, y, scale);
                }
            }
        }
        if let Operand::Read { view, .. } = x {
            if !view.layout().is_contiguous() {
                work.count_packed(y.layout().dims().iter().product());
            }
        }
        y.load(x, |values: &mut [Complex<T>]| {
            if values.is_empty() {
                return Ok(());
            }
            let lane_len = if inner == 1 { 0 } else { n };
            let zero = Complex::new(T::zero(), T::zero());
            // Short plans need none, and then the engine looks for no buffer.
            let scratch = match lane_len + plan.scratch_len {
                0 => &mut [],
                len => work.scratch(len, zero)?,
            };
            let (lane, scratch) = scratch.split_at_mut(lane_len);
            if inner == 1 {
                // The batch is contiguous: the plan takes all transforms.
                plan.fft.process_with_scratch(values, scratch);
            } else {
                for block in values.chunks_exact_mut(inner * n) {
                    for start in 0..inner {
                        let source = block[start..].iter().step_by(inner);
                        lane.iter_mut().zip(source).for_each(|(slot, &v)| *slot = v);
                        plan.fft.process_with_scratch(lane, scratch);
                        let target = block[start..].iter_mut().step_by(inner);
                        target.zip(&*lane).for_each(|(slot, &v)| *slot = v);
                    }
                }
            }
            if let Some(scale) = scale {
                values.iter_mut().for_each(|value| *value = *value * scale);
            }
            Ok(())
        })
    }
}

/// Transforms contiguous lanes from the operand into a compact destination of
/// the caller, without the copy that a transform in place needs.
///
/// A fresh output does not take this way: its elements are uninitialised, and
/// the provider accepts only initialised ones.
#[inline(never)]
fn transform_into<T: FftNum>(
    plan: &Plan<T>,
    work: &mut Workspace<'_>,
    x: View<'_>,
    y: &mut Target<'_>,
    scale: Option<T>,
) -> Result<(), Error>
where
    Complex<T>: Element,
{
    let x = x.map()?;
    let x = x.host::<Complex<T>>()?;
    let mut target = y.acquire_mut::<Complex<T>>()?;
    let values = target.as_mut_slice();
    if x.data().len() != values.len() {
        return Err(Error::Shape);
    }
    if !values.is_empty() {
        let zero = Complex::new(T::zero(), T::zero());
        let scratch = work.scratch(plan.direct_scratch_len, zero)?;
        plan.fft
            .process_immutable_with_scratch(x.data(), values, scratch);
        if let Some(scale) = scale {
            values.iter_mut().for_each(|value| *value = *value * scale);
        }
    }
    // SAFETY (K2): the target is compact, so its elements are exactly
    // `values`, and the provider wrote the transform of every lane to them.
    unsafe { target.finish() };
    Ok(())
}

impl Op for C2c {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else {
            return Err(Error::Shape);
        };
        if !matches!(x.dtype, DType::C32 | DType::C64) {
            return Err(Error::Unsupported);
        }
        cx.at_least(x.dims[self.axis(x.dims.len())?], Dim::new(1))?;
        y.push_like(x);
        Ok(())
    }

    #[inline]
    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::SameLayout,
        }]
    }

    /// The same on the host and on CUDA. A device of another backend refuses
    /// the call in `run`.
    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        if !target.is_host() && !cfg!(feature = "cuda") {
            Support::Unsupported
        } else if y.iter().all(TargetMeta::is_compact_overwrite) {
            Support::Native
        } else {
            Support::WithTemporary
        }
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let ([x], [y]) = (x, y) else {
            return Err(Error::Shape);
        };
        if e.cpu().is_none() {
            #[cfg(feature = "cuda")]
            {
                return cuda::transform(&mut e, self, *x, y);
            }
            #[cfg(not(feature = "cuda"))]
            return Err(Error::Unsupported);
        }
        self.on_host(&mut e, *x, y)
    }
}
