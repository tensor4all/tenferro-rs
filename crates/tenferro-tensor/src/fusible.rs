//! The public builder of an extension's fusible elementwise body.
//!
//! `ExtensionOp::fusible_elementwise_body` (spec `docs/spec/extension-op.md`
//! Section 4) returns a [`FusibleBody`]: an elementwise program over the
//! extension's inputs that the native planner may splice into a neighbouring
//! region. A body is opaque; [`FusibleBodyBuilder`] is the way to make one.
//!
//! These types are also re-exported from `tenferro_runtime::extension`.
//!
//! # Examples
//!
//! ```
//! use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
//! use tenferro_tensor::DType;
//!
//! // y = x * tanh(x)
//! let mut body = FusibleBody::builder(DType::F64, 1);
//! let x = body.input(0)?;
//! let t = body.apply(FusibleOp::Tanh, &[x])?;
//! let y = body.apply(FusibleOp::Multiply, &[x, t])?;
//! let body = body.finish(&[y])?;
//! assert_eq!((body.input_count(), body.output_count()), (1, 1));
//! # Ok::<(), tenferro_tensor::Error>(())
//! ```

use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
use crate::{DType, Error, Result};

const BUILDER: &str = "FusibleBodyBuilder";

/// The largest input count of a body. A plan stores one view per input, so an
/// unbounded count would exhaust memory in [`FusibleBodyBuilder::finish`].
const MAX_INPUT_COUNT: usize = u16::MAX as usize;

/// Distinguishes the values of one builder from those of another. It is only
/// kept in [`FusibleValue`] and the builder, never in a body or a plan.
static NEXT_BUILDER: AtomicU64 = AtomicU64::new(0);

/// An elementwise operation of a fusible body.
///
/// Each operation computes what the core tensor operation of the same name
/// computes, on operands of the body's dtype. The operand order of the binary
/// operations is that of the core operation.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
/// use tenferro_tensor::DType;
///
/// let mut body = FusibleBody::builder(DType::F32, 3);
/// let (x, lower, upper) = (body.input(0)?, body.input(1)?, body.input(2)?);
/// let y = body.apply(FusibleOp::Clamp, &[x, lower, upper])?;
/// assert_eq!(body.finish(&[y])?.input_count(), 3);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum FusibleOp {
    /// `a + b`.
    Add,
    /// `a - b`.
    Subtract,
    /// `a * b`.
    Multiply,
    /// `-a`.
    Negate,
    /// Complex conjugate; the identity on real dtypes.
    Conj,
    /// `a / b`.
    Divide,
    /// Remainder of `a / b`.
    Remainder,
    /// Absolute value. Refused for complex dtypes, where the result is real.
    Abs,
    /// NaN-propagating maximum of `a` and `b`.
    Maximum,
    /// NaN-propagating minimum of `a` and `b`.
    Minimum,
    /// `x` clamped to `[lower, upper]`; operands `x, lower, upper`.
    Clamp,
    /// `exp(a)`.
    Exp,
    /// Natural logarithm.
    Log,
    /// `sin(a)`.
    Sin,
    /// `cos(a)`.
    Cos,
    /// `tanh(a)`.
    Tanh,
    /// Square root.
    Sqrt,
    /// Reciprocal square root.
    Rsqrt,
    /// `a` to the power `b`.
    Pow,
    /// `exp(a) - 1`.
    Expm1,
    /// `log(1 + a)`.
    Log1p,
    /// Error function.
    Erf,
    /// Complementary error function.
    Erfc,
    /// `a * log(b)`, zero where `a` is zero.
    Xlogy,
    /// Logistic sigmoid.
    Sigmoid,
    /// `a * sigmoid(a)`.
    Silu,
    /// `log(1 + exp(a))`.
    Softplus,
    /// Gaussian error linear unit, `erf` form.
    Gelu,
    /// Gaussian error linear unit, `tanh` approximation.
    GeluTanh,
}

impl FusibleOp {
    /// The backend operation and its operand count.
    fn lower(self) -> (ElementwiseFusionOp, usize) {
        use ElementwiseFusionOp as P;
        match self {
            Self::Add => (P::Add, 2),
            Self::Subtract => (P::Subtract, 2),
            Self::Multiply => (P::Multiply, 2),
            Self::Negate => (P::Negate, 1),
            Self::Conj => (P::Conj, 1),
            Self::Divide => (P::Divide, 2),
            Self::Remainder => (P::Remainder, 2),
            Self::Abs => (P::Abs, 1),
            Self::Maximum => (P::Maximum, 2),
            Self::Minimum => (P::Minimum, 2),
            Self::Clamp => (P::Clamp, 3),
            Self::Exp => (P::Exp, 1),
            Self::Log => (P::Log, 1),
            Self::Sin => (P::Sin, 1),
            Self::Cos => (P::Cos, 1),
            Self::Tanh => (P::Tanh, 1),
            Self::Sqrt => (P::Sqrt, 1),
            Self::Rsqrt => (P::Rsqrt, 1),
            Self::Pow => (P::Pow, 2),
            Self::Expm1 => (P::Expm1, 1),
            Self::Log1p => (P::Log1p, 1),
            Self::Erf => (P::Erf, 1),
            Self::Erfc => (P::Erfc, 1),
            Self::Xlogy => (P::Xlogy, 2),
            Self::Sigmoid => (P::Sigmoid, 1),
            Self::Silu => (P::Silu, 1),
            Self::Softplus => (P::Softplus, 1),
            Self::Gelu => (P::Gelu, 1),
            Self::GeluTanh => (P::GeluTanh, 1),
        }
    }
}

/// A value of one [`FusibleBodyBuilder`]: an input or the result of an
/// operation.
///
/// A value belongs to the builder that returned it. Another builder refuses it
/// with a typed error.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
/// use tenferro_tensor::DType;
///
/// let mut first = FusibleBody::builder(DType::F64, 1);
/// let mut second = FusibleBody::builder(DType::F64, 1);
/// let x = first.input(0)?;
/// assert!(second.apply(FusibleOp::Exp, &[x]).is_err());
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct FusibleValue {
    builder: u64,
    index: usize,
}

/// An opaque elementwise program: what
/// `ExtensionOp::fusible_elementwise_body` returns.
///
/// A body has one dtype, shared by its inputs, every intermediate value and its
/// outputs. It has no view or broadcast operation: it describes an extension
/// whose inputs and outputs all have the same shape.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
/// use tenferro_tensor::DType;
///
/// let mut body = FusibleBody::builder(DType::F64, 1);
/// let x = body.input(0)?;
/// let y = body.apply(FusibleOp::GeluTanh, &[x])?;
/// let body = body.finish(&[y])?;
/// assert_eq!(body.dtype(), DType::F64);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct FusibleBody {
    plan: ElementwiseFusionPlan,
}

impl FusibleBody {
    /// Start a body of `input_count` inputs of `dtype`.
    ///
    /// A body has at most 65,535 inputs. This call accepts any count;
    /// [`FusibleBodyBuilder::input`] and [`FusibleBodyBuilder::finish`] refuse
    /// a larger one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::fusible::FusibleBody;
    /// use tenferro_tensor::DType;
    ///
    /// let mut body = FusibleBody::builder(DType::F64, 2);
    /// assert!(body.input(1).is_ok());
    /// assert!(body.input(2).is_err());
    /// ```
    pub fn builder(dtype: DType, input_count: usize) -> FusibleBodyBuilder {
        FusibleBodyBuilder {
            id: NEXT_BUILDER.fetch_add(1, Ordering::Relaxed),
            dtype,
            input_count,
            ops: Vec::new(),
        }
    }

    /// The dtype of the inputs, the intermediate values and the outputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::fusible::FusibleBody;
    /// use tenferro_tensor::DType;
    ///
    /// let mut body = FusibleBody::builder(DType::F32, 1);
    /// let x = body.input(0)?;
    /// assert_eq!(body.finish(&[x])?.dtype(), DType::F32);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dtype(&self) -> DType {
        self.plan.dtype()
    }

    /// The number of inputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::fusible::FusibleBody;
    /// use tenferro_tensor::DType;
    ///
    /// let mut body = FusibleBody::builder(DType::F32, 2);
    /// let x = body.input(0)?;
    /// assert_eq!(body.finish(&[x])?.input_count(), 2);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn input_count(&self) -> usize {
        self.plan.input_count()
    }

    /// The number of outputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::fusible::FusibleBody;
    /// use tenferro_tensor::DType;
    ///
    /// let mut body = FusibleBody::builder(DType::F32, 1);
    /// let x = body.input(0)?;
    /// assert_eq!(body.finish(&[x, x])?.output_count(), 2);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn output_count(&self) -> usize {
        self.plan.outputs().len()
    }
}

/// The runtime takes the backend program out of a body through this.
impl From<FusibleBody> for ElementwiseFusionPlan {
    fn from(body: FusibleBody) -> Self {
        body.plan
    }
}

/// Builds a [`FusibleBody`] one operation at a time.
///
/// Created by [`FusibleBody::builder`]. A call that returns an error leaves the
/// builder unchanged.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
/// use tenferro_tensor::DType;
///
/// let mut body = FusibleBody::builder(DType::F64, 2);
/// let (x, y) = (body.input(0)?, body.input(1)?);
/// let sum = body.apply(FusibleOp::Add, &[x, y])?;
/// let difference = body.apply(FusibleOp::Subtract, &[x, y])?;
/// assert_eq!(body.finish(&[sum, difference])?.output_count(), 2);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Debug)]
pub struct FusibleBodyBuilder {
    id: u64,
    dtype: DType,
    input_count: usize,
    ops: Vec<ElementwiseFusionInst>,
}

impl FusibleBodyBuilder {
    /// The value of input `index`, counted from zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Validation`] with `ValidationError::InvalidArgument` when the input
    /// count is above 65,535, or `index` is not smaller than the input count.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::fusible::FusibleBody;
    /// use tenferro_tensor::DType;
    ///
    /// let mut body = FusibleBody::builder(DType::F64, 1);
    /// let x = body.input(0)?;
    /// assert_eq!(x, body.input(0)?);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn input(&mut self, index: usize) -> Result<FusibleValue> {
        self.check_input_count()?;
        if index >= self.input_count {
            return Err(Error::invalid_argument(
                BUILDER,
                "index",
                format!(
                    "input {index} is out of range for {} inputs",
                    self.input_count
                ),
            ));
        }
        Ok(self.value(index))
    }

    /// Append `op` applied to `operands` and return its result.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Validation`] with `ValidationError::InvalidArgument` when the operand
    /// count is wrong for `op` or an operand belongs to another builder, and
    /// [`Error::UnsupportedDType`] for [`FusibleOp::Abs`] in a complex body.
    /// Other dtypes that a kernel does not support are reported when the body
    /// is executed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
    /// use tenferro_tensor::DType;
    ///
    /// let mut body = FusibleBody::builder(DType::C64, 1);
    /// let x = body.input(0)?;
    /// assert!(body.apply(FusibleOp::Conj, &[x]).is_ok());
    /// assert!(body.apply(FusibleOp::Abs, &[x]).is_err());
    /// assert!(body.apply(FusibleOp::Add, &[x]).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn apply(&mut self, op: FusibleOp, operands: &[FusibleValue]) -> Result<FusibleValue> {
        let (backend_op, arity) = op.lower();
        if operands.len() != arity {
            return Err(Error::invalid_argument(
                BUILDER,
                "operands",
                format!("{op:?} takes {arity} operands, got {}", operands.len()),
            ));
        }
        self.check_own("operands", operands)?;
        if op == FusibleOp::Abs && matches!(self.dtype, DType::C32 | DType::C64) {
            return Err(Error::unsupported_dtype(
                BUILDER,
                self.dtype,
                "Abs of a complex value is real, and a fusible body has one dtype",
            ));
        }
        // INVARIANT: no overflow. `op` takes at least one operand, and every
        // operand of this builder comes from a successful `input` or `apply`,
        // so `input_count <= MAX_INPUT_COUNT`; `ops.len()` is bounded by memory.
        let index = self.input_count + self.ops.len();
        let inputs = operands.iter().map(|value| value.index).collect();
        self.ops
            .push(ElementwiseFusionInst::new(backend_op, inputs));
        Ok(self.value(index))
    }

    /// Finish the body with `outputs`, in output-slot order.
    ///
    /// A value may be named more than once, and an input may be an output.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Validation`] with `ValidationError::InvalidArgument` when the body has no
    /// input or more than 65,535 inputs, has no output, or an output belongs to another builder.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::fusible::FusibleBody;
    /// use tenferro_tensor::DType;
    ///
    /// let body = FusibleBody::builder(DType::F64, 1);
    /// assert!(body.finish(&[]).is_err());
    /// ```
    pub fn finish(self, outputs: &[FusibleValue]) -> Result<FusibleBody> {
        self.check_input_count()?;
        if self.input_count == 0 {
            return Err(Error::invalid_argument(
                BUILDER,
                "input_count",
                "a fusible body needs at least one input",
            ));
        }
        if outputs.is_empty() {
            return Err(Error::invalid_argument(
                BUILDER,
                "outputs",
                "a fusible body needs at least one output",
            ));
        }
        self.check_own("outputs", outputs)?;
        let outputs = outputs.iter().map(|value| value.index).collect();
        Ok(FusibleBody {
            plan: ElementwiseFusionPlan::new(self.dtype, self.input_count, outputs, self.ops),
        })
    }

    fn check_input_count(&self) -> Result<()> {
        if self.input_count > MAX_INPUT_COUNT {
            return Err(Error::invalid_argument(
                BUILDER,
                "input_count",
                format!(
                    "a fusible body has at most {MAX_INPUT_COUNT} inputs, got {}",
                    self.input_count
                ),
            ));
        }
        Ok(())
    }

    fn value(&self, index: usize) -> FusibleValue {
        FusibleValue {
            builder: self.id,
            index,
        }
    }

    fn check_own(&self, argument: &'static str, values: &[FusibleValue]) -> Result<()> {
        if values.iter().any(|value| value.builder != self.id) {
            return Err(Error::invalid_argument(
                BUILDER,
                argument,
                "a value belongs to another builder",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
