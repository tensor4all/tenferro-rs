//! Operations and their single validated entry (K1–K5, O1–O3).

use std::{
    any::TypeId,
    fmt::{self, Debug},
    ops::{Deref, DerefMut},
    ptr,
};

use crate::{
    engine::{Engine, EngineTarget, Execution},
    inline::InlineVec,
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
/// ```
/// use tenferro_core::op::Op;
/// fn takes_op(_: &impl Op) {}
/// ```
pub trait Op: Debug + Send + Sync + 'static {
    /// Checks the operands and appends the dtype and shape of every output.
    /// Written with `cx`, it serves concrete and symbolic shapes (O1, O2).
    ///
    /// # Errors
    /// Returns [`Error::Shape`] or [`Error::Unsupported`] when the operands do
    /// not satisfy the operation's arity, dtype or shape rules.
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error>;

    /// Executes a validated invocation and finishes every target. The first
    /// step is [`Call::open`].
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] when the engine has no kernel for the
    /// operation, and kernel errors.
    fn run(&self, call: Call<'_>) -> Result<(), Error>;

    /// Reports how the complete invocation can be served. It runs no kernel.
    ///
    /// The default is a kernel that writes compact results on the host.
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
    fn aliases(&self) -> &[Alias] {
        &[]
    }
}

/// A validated operand.
///
/// A donated operand has no view: its elements are reachable only through the
/// target that took its storage, so no reader can remain (S2).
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
    /// A consumed operand whose elements are in an output's target.
    InTarget {
        /// The output that holds it.
        output: usize,
        /// Whether the kernel uses the complex conjugate of the elements.
        conj: bool,
    },
}

/// The validated targets of one invocation.
///
/// ```
/// use tenferro_core::op::Targets;
/// fn count(targets: &Targets<'_>) -> usize { targets.len() }
/// ```
pub struct Targets<'a>(pub(crate) InlineVec<Target<'a>, 4>);

impl<'a> Deref for Targets<'a> {
    type Target = [Target<'a>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Targets<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Debug for Targets<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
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
/// ```
/// use tenferro_core::op::Call;
/// fn takes_call(_: Call<'_>) {}
/// ```
#[derive(Debug)]
pub struct Call<'a> {
    op: Identity,
    engine: &'a mut Engine,
    inputs: &'a [Operand<'a>],
    targets: Targets<'a>,
}

impl<'a> Call<'a> {
    #[inline]
    pub(crate) fn new(
        op: &impl Op,
        engine: &'a mut Engine,
        inputs: &'a [Operand<'a>],
        targets: Targets<'a>,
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
    ) -> Result<(Execution<'a>, &'a [Operand<'a>], Targets<'a>), Error> {
        if self.op != Identity::of(op) {
            return Err(Error::WrongOp);
        }
        Ok((Execution(self.engine), self.inputs, self.targets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_kinds_check_storage_order_and_element_count() {
        let compact = |dims: &[usize]| Layout::compact(dims).unwrap();
        let relabel = AliasKind::CompactRelabel;
        assert!(relabel.admits(&compact(&[2, 3]), &compact(&[6])));
        assert!(relabel.admits(&compact(&[6]), &compact(&[3, 2])));
        assert!(!relabel.admits(&compact(&[2, 3]), &compact(&[5])));
        // Equal dims, but the elements are stored in the other order.
        let permuted = compact(&[2, 3]).reversed();
        assert_eq!(permuted.dims(), compact(&[3, 2]).dims());
        assert!(!relabel.admits(&permuted, &compact(&[3, 2])));
        assert!(!relabel.admits(&Layout::new(&[6], &[1], 1).unwrap(), &compact(&[6])));
        assert!(!AliasKind::SameLayout.admits(&compact(&[2, 3]), &compact(&[6])));
        assert!(AliasKind::SameLayout.admits(&compact(&[2, 3]), &compact(&[2, 3])));
    }
}
