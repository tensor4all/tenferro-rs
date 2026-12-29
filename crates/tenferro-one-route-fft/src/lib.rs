//! Stage 1 complex FFT for the validated host route.

use num_complex::Complex;
use rustfft::{Fft, FftNum, FftPlanner};
use std::sync::Arc;
use tenferro_core::{
    engine::Execution,
    layout::Layout,
    op::{Call, Error, Meta, Op},
    target::Target,
    tensor::{DType, Element, Tensor, TensorError},
};
use tenferro_cpu::one_route::CpuExt;

/// Scaling convention for a complex transform.
/// ```
/// let _ = tenferro_one_route_fft::Normalisation::Backward;
/// ```
#[derive(Debug, Clone, Copy)]
pub enum Normalisation {
    /// Divide the forward transform by its length.
    Forward,
    /// Divide the inverse transform by its length.
    Backward,
    /// Divide both directions by the square root of the length.
    Ortho,
}

/// One signed-axis complex FFT.
/// ```
/// use tenferro_one_route_fft::{C2c, Normalisation};
/// let _ = C2c { axis: -1, inverse: false, normalisation: Normalisation::Backward };
/// ```
#[derive(Debug)]
pub struct C2c {
    /// Axis; negative indices count from the end.
    pub axis: isize,
    /// Whether to transform in the inverse direction.
    pub inverse: bool,
    /// Scaling applied to the transform.
    pub normalisation: Normalisation,
}

impl C2c {
    fn axis(&self, dims: &[usize]) -> Result<usize, Error> {
        let rank = dims.len() as isize;
        let axis = if self.axis < 0 {
            self.axis + rank
        } else {
            self.axis
        };
        if rank > 8 || !(0..rank).contains(&axis) || dims[axis as usize] == 0 {
            return Err(Error::Shape);
        }
        Ok(axis as usize)
    }

    fn host<T: FftNum>(
        &self,
        engine: &mut Execution<'_>,
        x: &Tensor,
        y: &mut Target<'_>,
    ) -> Result<(), Error>
    where
        Complex<T>: Element,
    {
        let guard = x.map()?;
        let view = guard.host::<Complex<T>>()?;
        let dims = view.dims();
        let axis = self.axis(dims)?;
        let n = dims[axis];
        y.initialize(
            |mut i| {
                let mut offset = view.offset() as i128;
                for (&dim, &stride) in dims.iter().zip(view.strides()) {
                    offset += (i % dim) as i128 * stride as i128;
                    i /= dim;
                }
                view.data()[offset as usize]
            },
            |output| {
                if output.is_empty() {
                    return Ok(());
                }
                let inner: usize = dims[..axis].iter().product();
                let plan = engine.plan(n, self.inverse, || {
                    Arc::new(Plan(FftPlanner::<T>::new().plan_fft(
                        n,
                        if self.inverse {
                            rustfft::FftDirection::Inverse
                        } else {
                            rustfft::FftDirection::Forward
                        },
                    )))
                });
                let scale = match self.normalisation {
                    Normalisation::Ortho => 1.0 / (n as f64).sqrt(),
                    Normalisation::Forward if !self.inverse => 1.0 / n as f64,
                    Normalisation::Backward if self.inverse => 1.0 / n as f64,
                    _ => 1.0,
                };
                let zero = Complex::new(T::zero(), T::zero());
                let lane_len = if inner == 1 { 0 } else { n };
                let (lane, scratch) = engine
                    .scratch(lane_len + plan.0.get_inplace_scratch_len(), zero)
                    .split_at_mut(lane_len);
                for block in output.chunks_exact_mut(inner * n) {
                    if inner == 1 {
                        plan.0.process_with_scratch(block, scratch);
                    } else {
                        for start in 0..inner {
                            let elements = || (start..block.len()).step_by(inner);
                            for (dst, index) in lane.iter_mut().zip(elements()) {
                                *dst = block[index];
                            }
                            plan.0.process_with_scratch(lane, scratch);
                            for (i, &value) in lane.iter().enumerate() {
                                block[start + i * inner] = value;
                            }
                        }
                    }
                }
                if scale != 1.0 {
                    let scale = T::from_f64(scale).expect("finite FFT scale");
                    for value in output {
                        *value = *value * scale;
                    }
                }
                Ok(())
            },
        )
    }
}

struct Plan<T>(Arc<dyn Fft<T>>);

impl Op for C2c {
    fn infer(&self, inputs: &[&Tensor]) -> Result<Vec<Meta>, Error> {
        let [x] = inputs else {
            return Err(Error::Shape);
        };
        if !matches!(x.dtype(), DType::C32 | DType::C64) {
            return Err(Error::Unsupported);
        }
        self.axis(x.layout().dims())?;
        let _ = Layout::compact(x.layout().dims()).map_err(TensorError::from)?;
        Ok(vec![Meta {
            dtype: x.dtype(),
            dims: x.layout().dims().to_vec(),
        }])
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, inputs, mut targets) = call.open(self)?;
        if e.cpu().is_none() {
            return Err(Error::Unsupported);
        }
        let [x] = inputs else {
            return Err(Error::Shape);
        };
        let output = targets.get_mut(0).ok_or(Error::Shape)?;
        match x.dtype() {
            DType::C32 => self.host::<f32>(&mut e, x, output),
            DType::C64 => self.host::<f64>(&mut e, x, output),
            _ => Err(Error::Unsupported),
        }
    }
}
