//! Stage 1 complex FFT for the validated host route.

use num_complex::Complex;
use rustfft::{Fft, FftNum, FftPlanner};
use std::sync::Arc;
use tenferro_core::{
    engine::{EngineTarget, Execution},
    layout::Layout,
    op::{Alias, AliasKind, Call, Error, Meta, Op, Support},
    target::{Target, TargetMeta, TargetMode},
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
        let dims = x.layout().dims();
        let axis = self.axis(dims)?;
        let n = dims[axis];
        let inner: usize = dims[..axis].iter().product();
        let count: usize = dims.iter().product();
        let expected = Layout::compact(dims).map_err(TensorError::from)?;
        if y.layout() != &expected {
            return Err(Error::Layout);
        }
        if count == 0 {
            if y.is_fresh() {
                let guard = y.acquire_fresh::<Complex<T>>()?;
                // SAFETY (K2): the logical element count is zero.
                unsafe { guard.finish() };
            } else {
                let guard = y.acquire_mut::<Complex<T>>()?;
                // SAFETY (K2): the logical element count is zero.
                unsafe { guard.finish() };
            }
            return Ok(());
        }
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
        let transform =
            |output: &mut [Complex<T>], engine: &mut Execution<'_>| -> Result<(), Error> {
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
            };
        let compact_input = x.layout().is_compact();
        if compact_input && !y.is_donated() {
            if y.is_fresh() {
                let mut guard = y.acquire_fresh::<Complex<T>>()?;
                {
                    let xguard = x.map()?;
                    let view = xguard.host::<Complex<T>>()?;
                    let input = view.data();
                    if input.len() != count {
                        return Err(Error::Layout);
                    }
                    for (slot, &value) in guard.as_mut_slice().iter_mut().zip(input) {
                        slot.write(value);
                    }
                }
                let output = unsafe { guard.as_initialized_mut() };
                transform(output, engine)?;
                // SAFETY (K2): every logical element was written and transformed.
                unsafe { guard.finish() };
            } else {
                let mut guard = y.acquire_mut::<Complex<T>>()?;
                let output = guard.as_mut_slice();
                {
                    let xguard = x.map()?;
                    let view = xguard.host::<Complex<T>>()?;
                    let input = view.data();
                    if input.len() != count {
                        return Err(Error::Layout);
                    }
                    output.copy_from_slice(input);
                }
                transform(output, engine)?;
                // SAFETY (K2): every logical element was written and transformed.
                unsafe { guard.finish() };
            }
            return Ok(());
        }
        let values = {
            let guard = x.map()?;
            let view = guard.host::<Complex<T>>()?;
            let view_dims = view.dims();
            let mut values = Vec::with_capacity(count);
            for linear in 0..count {
                let mut rest = linear;
                let mut offset = view.offset() as i128;
                for (&dim, &stride) in view_dims.iter().zip(view.strides()) {
                    offset += (rest % dim) as i128 * stride as i128;
                    rest /= dim;
                }
                values.push(view.data()[offset as usize]);
            }
            values
        };
        if y.is_fresh() {
            let mut guard = y.acquire_fresh::<Complex<T>>()?;
            for (slot, value) in guard.as_mut_slice().iter_mut().zip(values) {
                slot.write(value);
            }
            let output = unsafe { guard.as_initialized_mut() };
            transform(output, engine)?;
            // SAFETY (K2): every logical element was written and transformed.
            unsafe { guard.finish() };
        } else {
            let mut guard = y.acquire_mut::<Complex<T>>()?;
            let output = guard.as_mut_slice();
            for (slot, value) in output.iter_mut().zip(values) {
                *slot = value;
            }
            transform(output, engine)?;
            // SAFETY (K2): every logical element was written and transformed.
            unsafe { guard.finish() };
        }
        Ok(())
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

    fn support(&self, target: &EngineTarget, inputs: &[Meta], outputs: &[TargetMeta]) -> Support {
        if !target.is_host()
            || inputs.len() != 1
            || outputs.len() != 1
            || !matches!(outputs[0].dtype, DType::C32 | DType::C64)
        {
            return Support::Unsupported;
        }
        let output = &outputs[0];
        if !matches!(output.mode, TargetMode::Overwrite) || !output.layout.is_compact() {
            return Support::WithTemporary;
        }
        Support::Native
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::SameLayout,
        }]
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
