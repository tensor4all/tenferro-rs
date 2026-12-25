//! Out-of-tree extension-operation mechanism.
//!
//! This module implements the [`ExtensionOp`] trait and its process-local
//! registry. Together they let external crates contribute fused primitives
//! that participate in the [`crate::std_tensor_op::StdTensorOp`] graph through
//! the single carrier variant
//! `StdTensorOp::Extension(Arc<dyn ExtensionOp>)`.
//!
//! See `docs/spec/extension-op.md` for the normative contract. Key points:
//!
//! - Identity / hashing / equality are expressed on the trait so the
//!   type-erased `Arc<dyn ExtensionOp>` carrier can satisfy
//!   `Clone + Hash + Eq + Send + Sync + 'static` (computegraph's
//!   `GraphOperation` requirements).
//! - AD rules are owned by the semantic AD registry in `tenferro-ad`; this
//!   extension-operation contract does not import an AD engine.
//! - Extension ops themselves do not require process-global registration.
//!   Frontends carry them directly as `Arc<dyn ExtensionOp>`.

use std::any::Any;
use std::error::Error as StdError;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::types::ValueRef;
use tenferro_tensor::backend::ElementwiseFusionPlan;
use tenferro_tensor::{DType, ErrorKind, ValidationKind};

use crate::std_tensor_op::StdTensorOp;
use crate::sym_dim::SymDim;
use crate::ExtensionShapeContext;

#[doc(hidden)]
pub use crate::shape_constraint::ExtensionShapeConstraint;

/// Canonical result of one extension metadata inference callback.
///
/// # Examples
///
/// ```rust
/// use tenferro_ops::ext_op::ExtensionShapeInference;
///
/// let inferred = ExtensionShapeInference {
///     output_metas: Vec::new(),
///     constraints: Vec::new(),
/// };
/// assert!(inferred.output_metas.is_empty());
/// assert!(inferred.constraints.is_empty());
/// ```
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtensionShapeInference {
    /// Output dtype and symbolic-shape metadata in output-slot order.
    pub output_metas: Vec<(DType, Vec<SymDim>)>,
    /// Shape requirements recorded by the callback.
    pub constraints: Vec<ExtensionShapeConstraint>,
}

/// Invoke an extension metadata callback after validating its declared arity.
///
/// # Examples
///
/// ```rust
/// use std::any::Any;
/// use std::sync::Arc;
/// use tenferro_ops::ext_op::{invoke_extension_shape_inference, ExtensionOp};
/// use tenferro_ops::{ExtensionShapeContext, SymDim};
/// use tenferro_tensor::DType;
///
/// #[derive(Clone, Debug)]
/// struct Identity;
///
/// impl ExtensionOp for Identity {
///     fn family_id(&self) -> &'static str { "example.identity.v1" }
///     fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}
///     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
///         other.as_any().downcast_ref::<Self>().is_some()
///     }
///     fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(self.clone()) }
///     fn as_any(&self) -> &dyn Any { self }
///     fn input_count(&self) -> usize { 1 }
///     fn output_count(&self) -> usize { 1 }
///     fn infer_output_meta(
///         &self,
///         ctx: &mut ExtensionShapeContext<'_>,
///     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
///         Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
///     }
/// }
///
/// let shape = [SymDim::from(3usize)];
/// let inferred = invoke_extension_shape_inference(
///     &Identity,
///     &[DType::F64],
///     &[&shape],
/// ).unwrap();
/// assert_eq!(inferred.output_metas, vec![(DType::F64, shape.to_vec())]);
/// ```
#[doc(hidden)]
pub fn invoke_extension_shape_inference(
    op: &dyn ExtensionOp,
    input_dtypes: &[DType],
    input_shapes: &[&[SymDim]],
) -> tenferro_tensor::Result<ExtensionShapeInference> {
    invoke_extension_shape_inference_with_subprograms(op, input_dtypes, input_shapes, &[])
}

/// [`invoke_extension_shape_inference`] for an operation that carries
/// sub-programs: `subprogram_outputs[i]` is the output metadata of sub-program
/// `i`, which the payload reads with
/// [`ExtensionShapeContext::subprogram_outputs`].
///
/// # Errors
///
/// Same as [`invoke_extension_shape_inference`].
///
/// # Examples
///
/// ```
/// use tenferro_ops::ext_op::{invoke_extension_shape_inference_with_subprograms, ExtensionOp};
///
/// fn output_count(op: &dyn ExtensionOp) -> tenferro_tensor::Result<usize> {
///     let inferred = invoke_extension_shape_inference_with_subprograms(op, &[], &[], &[])?;
///     Ok(inferred.output_metas.len())
/// }
/// ```
#[doc(hidden)]
pub fn invoke_extension_shape_inference_with_subprograms(
    op: &dyn ExtensionOp,
    input_dtypes: &[DType],
    input_shapes: &[&[SymDim]],
    subprogram_outputs: &[Vec<(DType, Vec<SymDim>)>],
) -> tenferro_tensor::Result<ExtensionShapeInference> {
    validate_input_arity("infer_output_meta", op, input_dtypes, input_shapes)?;

    let mut ctx =
        ExtensionShapeContext::new_for_inference(op.family_id(), input_dtypes, input_shapes);
    ctx.set_subprogram_outputs(subprogram_outputs);
    let output_metas = op.infer_output_meta(&mut ctx)?;
    if output_metas.len() != op.output_count() {
        return Err(tenferro_tensor::Error::invalid_argument(
            "extension",
            "output metadata",
            format!(
                "family_id={:?}: infer_output_meta produced {} output metadata entries; op declared {} outputs",
                op.family_id(),
                output_metas.len(),
                op.output_count()
            ),
        ));
    }

    Ok(ExtensionShapeInference {
        output_metas,
        constraints: ctx.into_constraints(),
    })
}

/// Run `infer_subprogram_inputs(index)` for one extension operation, over its
/// own operands.
///
/// # Errors
///
/// Returns the arity error of [`invoke_extension_shape_inference`] or any error
/// the payload's callback returns.
///
/// # Examples
///
/// ```
/// use tenferro_ops::ext_op::{invoke_extension_subprogram_inputs, ExtensionOp};
///
/// fn parameter_count(op: &dyn ExtensionOp) -> tenferro_tensor::Result<usize> {
///     Ok(invoke_extension_subprogram_inputs(op, 0, &[], &[])?.output_metas.len())
/// }
/// ```
#[doc(hidden)]
pub fn invoke_extension_subprogram_inputs(
    op: &dyn ExtensionOp,
    index: usize,
    input_dtypes: &[DType],
    input_shapes: &[&[SymDim]],
) -> tenferro_tensor::Result<ExtensionShapeInference> {
    validate_input_arity("infer_subprogram_inputs", op, input_dtypes, input_shapes)?;
    let mut ctx =
        ExtensionShapeContext::new_for_inference(op.family_id(), input_dtypes, input_shapes);
    let output_metas = op.infer_subprogram_inputs(index, &mut ctx)?;
    Ok(ExtensionShapeInference {
        output_metas,
        constraints: ctx.into_constraints(),
    })
}

fn validate_input_arity(
    callback: &str,
    op: &dyn ExtensionOp,
    input_dtypes: &[DType],
    input_shapes: &[&[SymDim]],
) -> tenferro_tensor::Result<()> {
    let expected_inputs = op.input_count();
    if input_dtypes.len() != expected_inputs || input_shapes.len() != expected_inputs {
        return Err(tenferro_tensor::Error::invalid_argument(
            "extension",
            "input metadata",
            format!(
                "family_id={:?}: {callback} expects {expected_inputs} input metadata entries, got {} dtypes and {} shapes",
                op.family_id(),
                input_dtypes.len(),
                input_shapes.len()
            ),
        ));
    }
    Ok(())
}

/// Error returned when an extension cannot expand itself into standard ops.
///
/// # Examples
///
/// ```
/// use tenferro_ops::ext_op::ExtensionLoweringError;
///
/// let err = ExtensionLoweringError::new("example extension cannot lower");
/// assert!(err.to_string().contains("cannot lower"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ExtensionLoweringError {
    /// A lowering failure that has no typed source.
    #[error("{message}")]
    Message {
        /// Human-readable lowering detail.
        message: String,
        /// Coarse classification supplied by the extension owner.
        kind: ErrorKind,
    },
    /// A lowering failure retaining the domain source that caused it.
    #[error("{source}")]
    Source {
        /// Coarse classification supplied by the extension owner.
        kind: ErrorKind,
        /// Original typed lowering source.
        #[source]
        source: Box<dyn StdError + Send + Sync + 'static>,
    },
}

impl ExtensionLoweringError {
    /// Create a lowering error with a human-readable diagnostic.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ops::ext_op::ExtensionLoweringError;
    ///
    /// let err = ExtensionLoweringError::new("shape must be static");
    /// assert_eq!(err.to_string(), "shape must be static");
    /// ```
    pub fn new(message: impl Into<String>) -> Self {
        Self::new_with_kind(
            ErrorKind::Validation(ValidationKind::InvalidArgument),
            message,
        )
    }

    /// Create a lowering error with an explicit coarse classification.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ops::ext_op::ExtensionLoweringError;
    /// use tenferro_tensor::ErrorKind;
    ///
    /// let err = ExtensionLoweringError::new_with_kind(
    ///     ErrorKind::Unsupported,
    ///     "extension is not supported by this lowering target",
    /// );
    /// assert_eq!(err.kind(), ErrorKind::Unsupported);
    /// ```
    pub fn new_with_kind(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self::Message {
            message: message.into(),
            kind,
        }
    }

    /// Create a lowering error while retaining a typed source.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::error::Error as _;
    /// use tenferro_ops::ext_op::ExtensionLoweringError;
    ///
    /// let source = std::io::Error::new(std::io::ErrorKind::Other, "shape unavailable");
    /// let err = ExtensionLoweringError::from_source(source);
    /// assert!(err.source().is_some());
    /// ```
    pub fn from_source<E>(source: E) -> Self
    where
        E: StdError + Send + Sync + 'static,
    {
        Self::from_source_with_kind(
            ErrorKind::Validation(ValidationKind::InvalidArgument),
            source,
        )
    }

    /// Create a lowering error with a typed source and explicit classification.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ops::ext_op::ExtensionLoweringError;
    /// use tenferro_tensor::ErrorKind;
    ///
    /// let err = ExtensionLoweringError::from_source_with_kind(
    ///     ErrorKind::BackendFailure,
    ///     std::io::Error::other("backend rejected lowering"),
    /// );
    /// assert_eq!(err.kind(), ErrorKind::BackendFailure);
    /// assert!(std::error::Error::source(&err).is_some());
    /// ```
    pub fn from_source_with_kind<E>(kind: ErrorKind, source: E) -> Self
    where
        E: StdError + Send + Sync + 'static,
    {
        Self::Source {
            kind,
            source: Box::new(source),
        }
    }

    /// Return the stable classification carried by this lowering failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ops::ext_op::ExtensionLoweringError;
    /// use tenferro_tensor::ErrorKind;
    ///
    /// let error = ExtensionLoweringError::new_with_kind(
    ///     ErrorKind::Unsupported,
    ///     "target has no lowering",
    /// );
    /// assert_eq!(error.kind(), ErrorKind::Unsupported);
    /// ```
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Message { kind, .. } | Self::Source { kind, .. } => *kind,
        }
    }
}

/// Result returned by [`ExtensionOp::lower_to_standard_ops`].
pub type ExtensionLoweringResult =
    std::result::Result<ExtensionStandardLowering, ExtensionLoweringError>;

/// Typed result of trying to lower an extension into standard tensor ops.
///
/// Callers branch on this enum instead of encoding unsupported capability as a
/// successful empty sentinel.
///
/// # Examples
///
/// ```
/// use tenferro_ops::ext_op::ExtensionStandardLowering;
///
/// let outcome = ExtensionStandardLowering::Unsupported;
/// assert!(matches!(outcome, ExtensionStandardLowering::Unsupported));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExtensionStandardLowering {
    /// The extension emitted standard tensor graph outputs.
    Lowered(Vec<ValueRef<StdTensorOp>>),
    /// The extension has no standard-op lowering for the supplied metadata.
    Unsupported,
}

/// The contract every out-of-tree extension primitive must satisfy.
///
/// Implementations appear in the core graph as
/// `StdTensorOp::Extension(Arc<dyn ExtensionOp>)`. Every method is part of the
/// `ExtensionOp` spec (`docs/spec/extension-op.md`); the short form:
///
/// - identity via [`family_id`][Self::family_id] + [`payload_hash`][Self::payload_hash]
///   + [`payload_eq`][Self::payload_eq];
/// - fixed arity via [`input_count`][Self::input_count] / [`output_count`][Self::output_count];
/// - shape / dtype inference via [`infer_output_meta`][Self::infer_output_meta];
/// - an optional core elementwise body via
///   [`fusible_elementwise_body`][Self::fusible_elementwise_body], which the
///   native planner may splice into an adjacent elementwise region;
/// - optional fixed-shape standard-op expansion via
///   [`lower_to_standard_ops`][Self::lower_to_standard_ops] for peer lowerers
///   such as XLA that cannot execute extension runtimes;
/// - AD via separately registered role-specific extension rules.
///
/// # Downcast convention
///
/// Implementations MUST also implement [`Any`] so that
/// [`ExtensionOp::payload_eq`] can downcast a trait-object reference to
/// the concrete type. The helper [`ExtensionOp::as_any`] returns
/// `&dyn Any` for this purpose. Implementations usually define it as
/// `fn as_any(&self) -> &dyn Any { self }`.
///
/// # Examples
///
/// ```
/// # use std::any::Any;
/// use std::sync::Arc;
/// use tenferro_ops::ext_op::ExtensionOp;
/// use tenferro_ops::{ExtensionShapeContext, SymDim};
/// use tenferro_tensor::DType;
///
/// #[derive(Clone, Debug)]
/// struct IdentityExt;
///
/// impl ExtensionOp for IdentityExt {
///     fn family_id(&self) -> &'static str { "example.identity.v1" }
///     fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}
///     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
///         other.as_any().downcast_ref::<IdentityExt>().is_some()
///     }
///     fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(self.clone()) }
///     fn as_any(&self) -> &dyn Any { self }
///     fn input_count(&self) -> usize { 1 }
///     fn output_count(&self) -> usize { 1 }
///     fn infer_output_meta(
///         &self,
///         ctx: &mut ExtensionShapeContext<'_>,
///     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
///         Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
///     }
/// }
///
/// let op: Arc<dyn ExtensionOp> = Arc::new(IdentityExt);
/// assert_eq!(op.input_count(), 1);
/// ```
pub trait ExtensionOp: Debug + Send + Sync + 'static {
    // ----- Identity, hashing, equality (spec Section 5) -----

    /// Stable, process-independent family identifier.
    ///
    /// MUST be unique per extension *family* (payload schema), not per
    /// *instance*, and MUST follow the reserved format
    /// `"<crate-name>.<op-name>.v<major>"`.
    fn family_id(&self) -> &'static str;

    /// Hash the payload (everything except `family_id`).
    ///
    /// Implementations MUST be pure and deterministic across calls on the same
    /// value. Hashes MUST NOT include transient state such as allocation
    /// addresses or atomically updated counters.
    fn payload_hash(&self, hasher: &mut dyn Hasher);

    /// Structural equality against another extension value.
    ///
    /// The carrier's `PartialEq` impl first compares `family_id`s. When the
    /// family IDs match, it calls `payload_eq`. Implementations MUST return
    /// `true` iff the payloads are semantically equal AND
    /// `other.family_id() == self.family_id()`.
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool;

    /// Deep-clone the payload behind an `Arc`.
    ///
    /// The carrier's `Clone` impl uses `Arc::clone` on the fast path; this
    /// method exists for rare cases that need a second independent `Arc`.
    fn clone_arc(&self) -> Arc<dyn ExtensionOp>;

    /// Upcast this extension to `&dyn Any` for downcasting in `payload_eq`.
    ///
    /// Implementations SHOULD return `self` verbatim. The method is
    /// object-safe (no `Self: Sized` bound) so it can be called on an
    /// `&dyn ExtensionOp`; that's what makes
    /// `other.as_any().downcast_ref::<ConcreteType>()` work from
    /// [`Self::payload_eq`] implementations.
    fn as_any(&self) -> &dyn Any;

    // ----- Arity (spec Section 6) -----

    /// Number of primal inputs. MUST be constant for any given
    /// `Arc<dyn ExtensionOp>` value.
    fn input_count(&self) -> usize;

    /// Number of outputs. MUST match the length of the vector returned by a
    /// successful [`Self::infer_output_meta`] call.
    fn output_count(&self) -> usize;

    /// Declare observable semantic effects for this extension payload.
    ///
    /// The compatibility default is deliberately `Undeclared`, not pure.
    /// Semantic-program construction rejects an undeclared payload so an
    /// extension cannot silently acquire purity during migration.
    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Undeclared
    }

    /// Declare semantic output aliasing for this extension payload.
    ///
    /// The compatibility default is deliberately `Undeclared`, not fresh.
    /// Execution-only users may continue to carry an older payload, while
    /// semantic-program construction requires an explicit declaration.
    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::Undeclared
    }

    /// Canonical identity of an externally defined scalar this operation carries.
    ///
    /// A semantic program's identity must be reproducible across processes, while an
    /// externally defined scalar's tag is a process-local `TypeId`. An operation
    /// whose inputs or outputs are externally defined declares the stable name here,
    /// and the runtime stamps it onto that operation's external value metadata. The
    /// name belongs to the contribution that owns the scalar, and two scalars must
    /// not share one.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::any::Any;
    /// use std::hash::Hasher;
    /// use tenferro_ops::ext_op::ExtensionOp;
    /// use tenferro_ops::{ExtensionShapeContext, SymDim};
    /// use tenferro_tensor::DType;
    ///
    /// #[derive(Clone, Debug)]
    /// struct Declared;
    ///
    /// impl ExtensionOp for Declared {
    ///     fn family_id(&self) -> &'static str {
    ///         "example.declared.v1"
    ///     }
    ///     fn payload_hash(&self, _hasher: &mut dyn Hasher) {}
    ///     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
    ///         other.as_any().downcast_ref::<Self>().is_some()
    ///     }
    ///     fn clone_arc(&self) -> std::sync::Arc<dyn ExtensionOp> {
    ///         std::sync::Arc::new(self.clone())
    ///     }
    ///     fn as_any(&self) -> &dyn Any {
    ///         self
    ///     }
    ///     fn input_count(&self) -> usize {
    ///         1
    ///     }
    ///     fn output_count(&self) -> usize {
    ///         1
    ///     }
    ///     fn scalar_identity(&self) -> Option<&'static str> {
    ///         Some("example.scalar.v1")
    ///     }
    ///     fn infer_output_meta(
    ///         &self,
    ///         _context: &mut ExtensionShapeContext<'_>,
    ///     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    ///         Ok(vec![(DType::F64, Vec::new())])
    ///     }
    /// }
    ///
    /// #[derive(Clone, Debug)]
    /// struct Undeclared;
    ///
    /// impl ExtensionOp for Undeclared {
    ///     fn family_id(&self) -> &'static str {
    ///         "example.undeclared.v1"
    ///     }
    ///     fn payload_hash(&self, _hasher: &mut dyn Hasher) {}
    ///     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
    ///         other.as_any().downcast_ref::<Self>().is_some()
    ///     }
    ///     fn clone_arc(&self) -> std::sync::Arc<dyn ExtensionOp> {
    ///         std::sync::Arc::new(self.clone())
    ///     }
    ///     fn as_any(&self) -> &dyn Any {
    ///         self
    ///     }
    ///     fn input_count(&self) -> usize {
    ///         1
    ///     }
    ///     fn output_count(&self) -> usize {
    ///         1
    ///     }
    ///     fn infer_output_meta(
    ///         &self,
    ///         _context: &mut ExtensionShapeContext<'_>,
    ///     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    ///         Ok(vec![(DType::F64, Vec::new())])
    ///     }
    /// }
    ///
    /// // A contribution declares the identity of its own scalar, and an operation
    /// // that carries no external scalar keeps the default.
    /// assert_eq!(Declared.scalar_identity(), Some("example.scalar.v1"));
    /// assert_eq!(Undeclared.scalar_identity(), None);
    /// ```
    fn scalar_identity(&self) -> Option<&'static str> {
        None
    }

    // ----- Shape and dtype inference (spec Section 7) -----

    /// Infer output dtypes and shapes for each output slot.
    ///
    /// The canonical inference driver validates arity before invoking this
    /// callback. Implementations MUST validate rank, dtype, axis, and other
    /// input-derived metadata through `ctx` before using it. Invalid public
    /// input must return a typed error rather than an empty sentinel or panic.
    ///
    /// On success, the returned vector MUST have length `self.output_count()`,
    /// one `(dtype, shape)` entry per output slot. Shapes use [`SymDim`] so
    /// extension ops compose with graph-global symbolic metadata.
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] for invalid rank, axis,
    /// or dtype metadata, or [`tenferro_tensor::Error::RuntimeState`] when the
    /// output contract cannot be inferred from unavailable metadata.
    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>>;

    // ----- Sub-programs (docs/design/subprograms.md) -----

    /// Number of sub-programs an operation with this payload carries.
    ///
    /// The default is zero. An operation with a non-zero count is built with
    /// `add_extension_with_subprograms` in `tenferro-runtime`, which takes one
    /// sub-program per index. [`Self::input_count`] counts this payload's own
    /// operands only; the captures of the sub-programs follow them as further
    /// operands of the operation and are not visible to shape inference through
    /// [`ExtensionShapeContext::input_shape`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ops::ext_op::ExtensionOp;
    ///
    /// fn carries_a_subprogram(op: &dyn ExtensionOp) -> bool {
    ///     op.subprogram_count() > 0
    /// }
    /// ```
    fn subprogram_count(&self) -> usize {
        0
    }

    /// State the metadata of the parameters of sub-program `index`, in the
    /// symbols of this operation's own operands.
    ///
    /// Return one `(dtype, shape)` per declared parameter of that sub-program,
    /// in order; captures are not listed. Requirements recorded on `ctx` become
    /// shape guards of the operation. Outputs of sub-programs are not available
    /// here.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ops::{ExtensionShapeContext, SymDim};
    /// use tenferro_tensor::DType;
    ///
    /// // The body of a payload's `infer_subprogram_inputs`: the callee maps a
    /// // vector like operand 0.
    /// fn like_first_operand(
    ///     ctx: &mut ExtensionShapeContext<'_>,
    /// ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    ///     Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// The default returns [`tenferro_tensor::Error::Validation`] with
    /// [`tenferro_tensor::ValidationError::InvalidArgument`]: a payload that
    /// declares sub-programs must implement this method. Implementations return
    /// the same typed errors as [`Self::infer_output_meta`].
    fn infer_subprogram_inputs(
        &self,
        _index: usize,
        _ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Err(tenferro_tensor::Error::invalid_argument(
            "ExtensionOp::infer_subprogram_inputs",
            "subprogram_count",
            format!(
                "family_id={:?} declares sub-programs but does not state their inputs",
                self.family_id()
            ),
        ))
    }

    /// Try to expand this extension into standard tensor graph operations.
    ///
    /// Return [`ExtensionStandardLowering::Lowered`] after adding only standard
    /// [`StdTensorOp`] operations to `builder`.
    /// [`ExtensionStandardLowering::Unsupported`] means a peer lowerer may try a
    /// configured fallback; an [`ExtensionLoweringError`] remains a real
    /// lowering failure and must not be converted into a capability miss.
    ///
    /// # Errors
    ///
    /// Returns [`ExtensionLoweringError`] when the payload or input metadata
    /// cannot be lowered safely.
    fn lower_to_standard_ops(
        &self,
        _builder: &mut GraphBuilder<StdTensorOp>,
        _inputs: &[ValueRef<StdTensorOp>],
        _input_dtypes: &[DType],
        _input_shapes: &[&[SymDim]],
    ) -> ExtensionLoweringResult {
        Ok(ExtensionStandardLowering::Unsupported)
    }

    /// Optionally return an equivalent op that produces only live outputs.
    ///
    /// `live_outputs` is aligned with this op's current output slots. Return
    /// `None` when the family does not support output pruning. Return
    /// `Some(op)` only when the new op's outputs are exactly the live output
    /// slots, in ascending slot order, and `op.output_count()` equals the
    /// number of `true` entries in `live_outputs`.
    fn prune_outputs(&self, _live_outputs: &[bool]) -> Option<Arc<dyn ExtensionOp>> {
        None
    }

    /// Optionally expose this payload as one core elementwise program.
    ///
    /// Return `Some(plan)` only when this extension, for inputs and outputs of
    /// `dtype`, is exactly the elementwise program `plan` (spec Section 4,
    /// "Fusible elementwise body"): `plan.input_count()` equals
    /// [`Self::input_count`], `plan.outputs().len()` equals
    /// [`Self::output_count`], `plan.dtype()` equals `dtype`, and every input
    /// view is the identity. The native planner may then splice the program
    /// into an adjacent elementwise region instead of dispatching the
    /// extension as its own command.
    ///
    /// The extension's standalone kernel MUST come from the same constructor
    /// as the returned program, so that the standalone result and the spliced
    /// result are bit-identical. `tenferro_runtime::extension::execute_fusible_body`
    /// is that standalone kernel: an extension runtime that forwards to it
    /// cannot drift from its body.
    ///
    /// The default is `None`: the extension stays a single-instruction
    /// boundary, which is how every extension behaved before this hook.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::any::Any;
    /// use std::sync::Arc;
    /// use tenferro_ops::ext_op::ExtensionOp;
    /// use tenferro_ops::{ExtensionShapeContext, SymDim};
    /// use tenferro_tensor::backend::{
    ///     ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan,
    /// };
    /// use tenferro_tensor::DType;
    ///
    /// /// `x * tanh(x)`, built in one place for the standalone kernel and the splice.
    /// fn body(dtype: DType) -> ElementwiseFusionPlan {
    ///     ElementwiseFusionPlan::new(
    ///         dtype,
    ///         1,
    ///         vec![2],
    ///         vec![
    ///             ElementwiseFusionInst::new(ElementwiseFusionOp::Tanh, vec![0]),
    ///             ElementwiseFusionInst::new(ElementwiseFusionOp::Multiply, vec![0, 1]),
    ///         ],
    ///     )
    /// }
    ///
    /// #[derive(Clone, Debug)]
    /// struct XTanhX;
    ///
    /// impl ExtensionOp for XTanhX {
    ///     fn family_id(&self) -> &'static str { "example.xtanhx.v1" }
    ///     fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}
    ///     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
    ///         other.as_any().is::<Self>()
    ///     }
    ///     fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(self.clone()) }
    ///     fn as_any(&self) -> &dyn Any { self }
    ///     fn input_count(&self) -> usize { 1 }
    ///     fn output_count(&self) -> usize { 1 }
    ///     fn infer_output_meta(
    ///         &self,
    ///         ctx: &mut ExtensionShapeContext<'_>,
    ///     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    ///         Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    ///     }
    ///     fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
    ///         matches!(dtype, DType::F32 | DType::F64).then(|| body(dtype))
    ///     }
    /// }
    ///
    /// assert!(XTanhX.fusible_elementwise_body(DType::F64).is_some());
    /// assert!(XTanhX.fusible_elementwise_body(DType::I64).is_none());
    /// ```
    fn fusible_elementwise_body(&self, _dtype: DType) -> Option<ElementwiseFusionPlan> {
        None
    }

    // AD rules are registered separately in `tenferro-ad`.
}

/// Access mode for one extension-declared semantic resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExtensionEffectAccess {
    /// Read-only access.
    Read,
    /// Mutating access.
    Write,
}

/// Backend-neutral resource access declared by an extension payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExtensionEffect {
    /// Stable versioned resource family.
    pub family: &'static str,
    /// Family-local resource identity.
    pub key: u64,
    /// Read or write access.
    pub access: ExtensionEffectAccess,
}

/// Explicit effect declaration returned by an extension payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtensionEffectDeclaration<'a> {
    /// The payload has not been migrated to the semantic contract.
    Undeclared,
    /// Complete ordered effect list; an empty slice explicitly means pure.
    Declared(&'a [ExtensionEffect]),
}

/// One extension-declared output alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExtensionAlias {
    /// The output is semantically fresh.
    Fresh {
        /// Operation-local output index.
        output: usize,
    },
    /// The output is a view of an input.
    ViewOf {
        /// Operation-local output index.
        output: usize,
        /// Operation-local input index.
        input: usize,
    },
    /// The output must alias an input.
    MustAlias {
        /// Operation-local output index.
        output: usize,
        /// Operation-local input index.
        input: usize,
    },
    /// The output aliases an external typed resource.
    ExternalAlias {
        /// Operation-local output index.
        output: usize,
        /// Stable versioned resource family.
        family: &'static str,
        /// Family-local resource identity.
        key: u64,
    },
}

/// Explicit alias declaration returned by an extension payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtensionAliasDeclaration<'a> {
    /// The payload has not been migrated to the semantic contract.
    Undeclared,
    /// Every output is semantically fresh.
    AllFresh,
    /// Complete ordered alias list.
    Declared(&'a [ExtensionAlias]),
}

/// Thin adapter that lets a generic `H: Hasher` satisfy the object-safe
/// `&mut dyn Hasher` signature required by [`ExtensionOp::payload_hash`].
///
/// Only `write` and `finish` are load-bearing from the generic hasher; the
/// various `write_u8` / `write_u16` default implementations in `Hasher`
/// delegate to `write`. The adapter preserves that behaviour.
pub(crate) struct DynHasherProxy<'a, H: Hasher + ?Sized> {
    inner: &'a mut H,
}

impl<'a, H: Hasher + ?Sized> DynHasherProxy<'a, H> {
    pub(crate) fn new(inner: &'a mut H) -> Self {
        Self { inner }
    }
}

impl<H: Hasher + ?Sized> Hasher for DynHasherProxy<'_, H> {
    fn finish(&self) -> u64 {
        self.inner.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        self.inner.write(bytes);
    }
}

/// Hash an `Arc<dyn ExtensionOp>` payload using the extension's
/// [`ExtensionOp::family_id`] plus [`ExtensionOp::payload_hash`]. Shared
/// between the `StdTensorOp::Extension` carrier's `Hash` impl and callers
/// that need to fingerprint an `ExtensionOp` independently.
pub(crate) fn hash_extension<H: Hasher>(op: &(dyn ExtensionOp + '_), state: &mut H) {
    op.family_id().as_bytes().hash(state);
    op.payload_hash(&mut DynHasherProxy::new(state));
}

/// Structural equality used by the `StdTensorOp::Extension` carrier.
///
/// Short-circuits on `family_id` inequality so two extensions with
/// accidentally similar payloads but different families cannot be unified
/// by the op interner.
pub(crate) fn ext_op_eq(a: &dyn ExtensionOp, b: &dyn ExtensionOp) -> bool {
    a.family_id() == b.family_id() && a.payload_eq(b)
}
