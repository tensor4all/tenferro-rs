//! Operations and their single validated entry (K1–K5, O1–O3).

use std::{any::TypeId, fmt::Debug, ptr};

use crate::{
    engine::{Engine, EngineTarget, Execution},
    layout::Layout,
    target::{Target, TargetMeta},
    tensor::View,
};

pub use crate::{
    combine::Combine,
    entry::{apply, apply_outputs, run_into, run_into_with_modes, Input, NO_INPUTS},
    error::Error,
    shapes::{Bindings, Dim, Dims, Extent, GuardKind, Meta, Metas, ShapeGuard, Shapes},
};

/// Whether an operation can produce the requested destinations.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::Support;
/// assert_ne!(Support::Native, Support::WithTemporary);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// The result is written without staging a full result.
    Native,
    /// The entry stages a full result and copies or combines it (K4, O3).
    WithTemporary,
    /// No kernel for this invocation.
    Unsupported,
}

/// How an output may reuse an operand's storage (S2). Fresh outputs are
/// compact, so both conditions ask for a compact operand.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::AliasKind;
/// assert_ne!(AliasKind::SameLayout, AliasKind::CompactRelabel);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasKind {
    /// Every element keeps its index.
    SameLayout,
    /// Every element keeps its place in column-major order; the extents may
    /// differ.
    CompactRelabel,
}

impl AliasKind {
    /// Whether an operand laid out as `x` can hold the compact output `y`.
    #[inline]
    pub(crate) fn admits(self, x: &Layout, y: &Layout) -> bool {
        // A permuted operand can have the extents of the output and still
        // store its elements in another order.
        x.is_compact()
            && y.is_compact()
            && match self {
                Self::SameLayout => x.dims() == y.dims(),
                Self::CompactRelabel => x.element_count() == y.element_count(),
            }
    }
}

/// Declaration that an output may overwrite a consumed operand (S2).
///
/// Whether it does depends on the call, for example on another handle of the
/// operand. The kernel must therefore accept the operand in either form, and
/// use it for this output: no other target can load it once it is donated.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::{Alias, AliasKind};
/// let alias = Alias { input: 0, output: 0, kind: AliasKind::SameLayout };
/// assert_eq!(alias.output, 0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alias {
    /// Operand index.
    pub input: usize,
    /// Output index.
    pub output: usize,
    /// Condition on the operand's layout.
    pub kind: AliasKind,
}

/// An operation: one shape rule and one kernel per device.
///
/// There is no registration. A type that implements the trait is ready to
/// use; see the [crate example](crate).
///
/// # Examples
///
/// ```
/// use tenferro_core::{
///     engine::{Device, Engine},
///     op::{apply, Call, Error, Meta, Metas, Op, Operand, Shapes},
///     tensor::Tensor,
/// };
///
/// /// Fills its output with the first element of its operand.
/// #[derive(Debug)]
/// struct First;
///
/// impl Op for First {
///     fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
///         y.push(x[0].clone());
///         Ok(())
///     }
///
///     fn run(&self, call: Call<'_>) -> Result<(), Error> {
///         let (_, x, y) = call.open(self)?;
///         let Operand::Read { view, .. } = &x[0] else {
///             return Err(Error::Unsupported);
///         };
///         let first = view.map()?.host::<f64>()?.data()[0];
///         y[0].acquire_fresh::<f64>()?.fill(first)
///     }
/// }
///
/// struct Host;
/// impl Device for Host {}
/// let x = Tensor::new([2], &[3.0, 4.0])?.into_dyn();
/// let y = apply(&First, &mut Engine::new(Host), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), [3.0, 3.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait Op: Debug + Send + Sync + 'static {
    /// Checks the operands and appends the dtype and shape of every output.
    /// Written with `cx`, it serves concrete and symbolic shapes (O1, O2).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Error, Meta, Metas, Op, Shapes};
    /// fn outputs(op: &impl Op, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
    ///     op.infer(cx, x, y)
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Shape`] or [`Error::Unsupported`] when the operands do
    /// not satisfy the operation's arity, dtype or shape rules.
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error>;

    /// Executes a validated invocation and finishes every target. The first
    /// step is [`Call::open`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Call, Error, Op};
    /// // Only the op that the entry validated can open the call.
    /// fn forward(op: &impl Op, call: Call<'_>) -> Result<(), Error> { op.run(call) }
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] when the engine has no kernel for the
    /// operation, and kernel errors.
    fn run(&self, call: Call<'_>) -> Result<(), Error>;

    /// Reports how the complete invocation can be served. It runs no kernel.
    ///
    /// The default is a kernel that writes compact results on the host.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::EngineTarget, op::{Meta, Op, Support}, target::TargetMeta};
    /// fn is_direct(op: &impl Op, x: &[Meta], y: &[TargetMeta<'_>]) -> bool {
    ///     matches!(op.support(&EngineTarget::host(), x, y), Support::Native)
    /// }
    /// ```
    fn support(&self, target: &EngineTarget, x: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        let _ = x;
        if !target.is_host() {
            Support::Unsupported
        } else if y.iter().all(TargetMeta::is_compact_overwrite) {
            Support::Native
        } else {
            Support::WithTemporary
        }
    }

    /// Declares outputs that may reuse a consumed operand's storage (S2).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::Op;
    /// fn may_reuse_an_operand(op: &impl Op) -> bool { !op.aliases().is_empty() }
    /// ```
    fn aliases(&self) -> &[Alias] {
        &[]
    }

    /// Reduction depth hint for fresh-output first touch.
    ///
    /// Only contraction ops return `Some(depth)`, the product of the contracted
    /// extents. Every other op returns `None` and its fresh outputs are never
    /// first-touched.
    #[doc(hidden)]
    fn first_touch_depth(&self, _x: &[Meta]) -> Option<usize> {
        None
    }
}

/// A validated operand.
///
/// A donated operand has no view: its elements are reachable only through the
/// target that took its storage, so no reader can remain (S2).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::Operand, tensor::Tensor};
/// let x = Tensor::new([1], &[1.0])?;
/// let operand = Operand::Read { view: x.view(), conj: false };
/// assert!(matches!(operand, Operand::Read { conj: false, .. }));
/// # Ok::<(), tenferro_core::tensor::TensorError>(())
/// ```
///
/// An operand does not outlive the call:
///
/// ```compile_fail
/// use tenferro_core::op::Operand;
/// fn escape(operand: Operand<'_>) -> Operand<'static> { operand }
/// ```
#[derive(Debug, Clone, Copy)]
pub enum Operand<'a> {
    /// A read-only operand.
    Read {
        /// Its storage and layout.
        view: View<'a>,
        /// Whether the kernel uses the complex conjugate of the elements.
        conj: bool,
    },
    /// A consumed operand whose elements are in an output's target. No other
    /// target can load it.
    InTarget {
        /// The output that holds it.
        output: usize,
        /// Whether the kernel uses the complex conjugate of the elements.
        conj: bool,
    },
}

/// Type and address of an op. Values without size have no address to compare
/// and are interchangeable within their type (K3a).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Identity(TypeId, *const ());

impl Identity {
    #[inline]
    fn of<O: Op>(op: &O) -> Self {
        let address = if size_of::<O>() == 0 {
            ptr::null()
        } else {
            ptr::from_ref(op).cast()
        };
        Self(TypeId::of::<O>(), address)
    }
}

/// A validated invocation. Only the entry can make one, it cannot be cloned,
/// and only the op that was validated can open it (K3a).
///
/// # Examples
///
/// ```
/// use tenferro_core::op::Call;
/// fn takes_call(_: Call<'_>) {}
/// ```
#[derive(Debug)]
pub struct Call<'a> {
    op: Identity,
    engine: &'a mut Engine,
    inputs: &'a [Operand<'a>],
    targets: &'a mut [Target<'a>],
}

impl<'a> Call<'a> {
    #[inline]
    pub(crate) fn new(
        op: &impl Op,
        engine: &'a mut Engine,
        inputs: &'a [Operand<'a>],
        targets: &'a mut [Target<'a>],
    ) -> Self {
        Self {
            op: Identity::of(op),
            engine,
            inputs,
            targets,
        }
    }

    /// Gives the validated op its engine, operands and targets.
    ///
    /// # Errors
    /// Returns [`Error::WrongOp`] for a different op type or a different
    /// non-zero-sized instance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::{Call, Error, Op};
    /// fn arity(call: Call<'_>, op: &impl Op) -> Result<usize, Error> {
    ///     let (_engine, x, _y) = call.open(op)?;
    ///     Ok(x.len())
    /// }
    /// ```
    #[inline]
    pub fn open(
        self,
        op: &impl Op,
    ) -> Result<(Execution<'a>, &'a [Operand<'a>], &'a mut [Target<'a>]), Error> {
        if self.op != Identity::of(op) {
            return Err(Error::WrongOp);
        }
        Ok((Execution(self.engine), self.inputs, self.targets))
    }
}

#[cfg(test)]
mod tests;
