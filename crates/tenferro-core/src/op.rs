//! Validated invocation for exact, fresh host outputs.

use crate::{
    engine::{Engine, Execution},
    layout::Layout,
    storage::{HostPool, Native},
    tensor::{DType, Element, Tensor, TensorError},
};
use std::{
    any::TypeId,
    fmt::Debug,
    panic::{catch_unwind, AssertUnwindSafe},
};

/// Failure of validation or execution.
///
/// ```
/// use tenferro_core::op::Error;
/// assert_eq!(Error::Shape.to_string(), "invalid operation shape or arity");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid inferred or supplied geometry.
    #[error("invalid operation shape or arity")]
    Shape,
    /// No kernel for this invocation.
    #[error("unsupported invocation")]
    Unsupported,
    /// The call belongs to a different op instance.
    #[error("validated call opened by a different op")]
    WrongOp,
    /// A kernel returned without a complete output.
    #[error("output was not completed")]
    Unwritten,
    /// A panic broke this engine; recovery is required.
    #[error("engine broken: {0}")]
    EngineBroken(String),
    /// The tensor cannot be constructed or mapped.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// An operation with one exact host output.
///
/// ```
/// use tenferro_core::op::Op;
/// fn takes_op(_: &impl Op) {}
/// ```
pub trait Op: Debug + Send + Sync + 'static {
    /// Validates input metadata and infers the output dtype and shape.
    fn infer(&self, inputs: &[&Tensor]) -> Result<(DType, Layout), Error>;
    /// Executes a validated invocation and completes its target.
    fn run(&self, call: Call<'_>) -> Result<(), Error>;
}

/// A single-use invocation bound to the validated operation instance.
///
/// ```
/// use tenferro_core::op::Call;
/// fn takes_call(_: Call<'_>) {}
/// ```
pub struct Call<'a> {
    op: (TypeId, *const ()),
    engine: &'a mut Engine,
    inputs: &'a [&'a Tensor],
    target: Target<'a>,
}

fn identity<O: Op>(op: &O) -> (TypeId, *const ()) {
    (
        TypeId::of::<O>(),
        if size_of::<O>() == 0 {
            std::ptr::null()
        } else {
            std::ptr::from_ref(op).cast()
        },
    )
}

impl<'a> Call<'a> {
    /// Consumes the call, exposing its validated resources to the original op.
    ///
    /// # Errors
    /// Rejects a different op type or non-zero-sized instance.
    ///
    /// ```
    /// use tenferro_core::op::{Call, Error, Op};
    /// fn validate(call: Call<'_>, op: &impl Op) -> Result<(), Error> {
    ///     let (_, _, _) = call.open(op)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn open(
        self,
        op: &impl Op,
    ) -> Result<(Execution<'a>, &'a [&'a Tensor], Target<'a>), Error> {
        if self.op != identity(op) {
            return Err(Error::WrongOp);
        }
        Ok((Execution(self.engine), self.inputs, self.target))
    }
}

/// Exclusive access to an exact, compact, fresh output.
///
/// ```
/// use tenferro_core::op::Target;
/// fn takes_target(_: Target<'_>) {}
/// ```
pub struct Target<'a> {
    dtype: DType,
    layout: Layout,
    pool: HostPool,
    result: &'a mut Option<Tensor>,
}

impl Target<'_> {
    /// Initializes the compact output, updates it in place and marks it complete.
    ///
    /// # Errors
    /// Rejects a dtype mismatch, allocation failure or failed update.
    ///
    /// ```
    /// use tenferro_core::op::{Error, Target};
    /// fn write(target: &mut Target<'_>) -> Result<(), Error> {
    ///     target.initialize(|_| 0_f64, |values| { values.fill(2.0); Ok(()) })
    /// }
    /// ```
    pub fn initialize<T: Element>(
        &mut self,
        value: impl FnMut(usize) -> T,
        update: impl FnOnce(&mut [T]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        *self.result = None;
        if self.dtype != T::TYPE {
            return Err(TensorError::DType.into());
        }
        let len = self.layout.span().map_err(TensorError::from)?.end;
        let mut block = Native::generate(len, Some(&self.pool), value)?;
        update(
            block
                .as_unique_slice_mut()
                .expect("fresh block is exclusive and typed"),
        )?;
        *self.result = Some(Tensor::from_native(self.layout.clone(), self.dtype, block));
        Ok(())
    }
}

/// Runs an op through the validated entry and publishes its fresh output.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Tensor, Error> {
///     apply(op, e, &[x])
/// }
/// ```
pub fn apply(op: &impl Op, engine: &mut Engine, inputs: &[&Tensor]) -> Result<Tensor, Error> {
    invoke(op, engine, inputs)
}

fn invoke(op: &impl Op, engine: &mut Engine, inputs: &[&Tensor]) -> Result<Tensor, Error> {
    if let Some(cause) = &engine.broken {
        return Err(Error::EngineBroken(cause.clone()));
    }
    let (dtype, inferred) = op.infer(inputs)?;
    let layout = Layout::compact(inferred.dims()).map_err(TensorError::from)?;
    for input in inputs {
        input.map()?;
    }
    let mut result = None;
    let target = Target {
        dtype,
        layout,
        pool: engine.pool.clone(),
        result: &mut result,
    };
    let call = Call {
        op: identity(op),
        engine,
        inputs,
        target,
    };
    match catch_unwind(AssertUnwindSafe(|| op.run(call))) {
        Ok(outcome) => outcome?,
        Err(payload) => {
            let cause = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("non-string kernel panic")
                .to_owned();
            engine.broken = Some(cause.clone());
            return Err(Error::EngineBroken(cause));
        }
    }
    result.ok_or(Error::Unwritten)
}
