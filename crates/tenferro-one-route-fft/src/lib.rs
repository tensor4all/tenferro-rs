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
    engine::{EngineTarget, Execution},
    op::{Alias, AliasKind, Call, Dim, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::{DType, Element},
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
}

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
            Ok(Arc::new(Plan { fft, scratch_len }))
        })?;
        let scale = match self.scale(n) {
            Some(scale) => Some(T::from_f64(scale).ok_or(Error::Unsupported)?),
            None => None,
        };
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
            let (lane, scratch) = work
                .scratch(lane_len + plan.scratch_len, zero)?
                .split_at_mut(lane_len);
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

    /// The CUDA kernel does not scale yet, and a device without it refuses
    /// the call in `run`.
    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        let direct = y.iter().all(TargetMeta::is_compact_overwrite);
        if target.is_host() {
            if direct {
                Support::Native
            } else {
                Support::WithTemporary
            }
        } else if cfg!(feature = "cuda") && direct && self.scale(1).is_none() {
            Support::Native
        } else {
            Support::Unsupported
        }
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let ([x], [y]) = (x, y) else {
            return Err(Error::Shape);
        };
        if e.cpu().is_none() {
            #[cfg(feature = "cuda")]
            if self.scale(1).is_none() {
                let axis = self.axis(y.layout().dims().len())?;
                return cuda::transform(&mut e, axis, self.direction, *x, y);
            }
            return Err(Error::Unsupported);
        }
        match y.dtype() {
            DType::C32 => self.host::<f32>(&mut e, *x, y),
            DType::C64 => self.host::<f64>(&mut e, *x, y),
            _ => Err(Error::Unsupported),
        }
    }
}
