//! Runtime-owned context passed to prepared extension operations.
//!
//! Extension dispatch is owned by [`crate::Runtime`] through installed
//! [`crate::ExtensionModule`] values. This module intentionally exposes only the
//! backend/cache context that prepared operations receive at execution time.

use std::fmt;

use tenferro_tensor::{Engine, Tensor, TensorRead, TensorWrite};

use crate::runtime::subprogram_run;
use crate::{ExecutionEngine, PreparedSubprograms};

use crate::extension_cache::ExtensionCacheStore;

/// Backend and cache state passed to one prepared extension execution.
///
/// Extension crates should obtain this value from their hidden
/// [`crate::PreparedOperationExecutor`] bridge and use it only for the duration
/// of that call.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu::CpuEngine;
/// use tenferro_tensor::{Tensor, TensorElementwise, TensorRead};
/// use tenferro_runtime::{
///     ExtensionCacheSelector, ExtensionCacheStore, ExtensionExecutionContext,
/// };
///
/// let mut engine = CpuEngine::serial();
/// let mut caches = ExtensionCacheStore::new();
/// let mut context = ExtensionExecutionContext::new(&mut engine, &mut caches);
/// let lhs = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
/// let rhs = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap();
/// let output = context
///     .backend_mut()
///     .add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
///     .unwrap();
///
/// assert_eq!(output.as_slice::<f64>().unwrap(), &[4.0, 6.0]);
/// assert_eq!(context.caches().stats(ExtensionCacheSelector::All).entries, 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// The context cannot outlive the engine and cache state it borrows.
///
/// ```compile_fail
/// use tenferro_cpu::CpuEngine;
/// use tenferro_runtime::{ExtensionCacheStore, ExtensionExecutionContext};
///
/// fn leak_context() -> ExtensionExecutionContext<'static, CpuEngine> {
///     let mut engine = CpuEngine::serial();
///     let mut caches = ExtensionCacheStore::new();
///     ExtensionExecutionContext::new(&mut engine, &mut caches)
/// }
/// ```
pub struct ExtensionExecutionContext<'a, B: Engine + ?Sized> {
    backend: &'a mut B,
    caches: &'a mut ExtensionCacheStore,
    subprograms: PreparedSubprograms,
}

impl<B: Engine + ?Sized> fmt::Debug for ExtensionExecutionContext<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtensionExecutionContext")
            .field("backend_type", &std::any::type_name::<B>())
            .field("caches", &self.caches)
            .finish_non_exhaustive()
    }
}

impl<'a, B: Engine + ?Sized> ExtensionExecutionContext<'a, B> {
    /// Build a context from externally-owned backend and cache state.
    pub fn new(backend: &'a mut B, caches: &'a mut ExtensionCacheStore) -> Self {
        Self {
            backend,
            caches,
            subprograms: PreparedSubprograms::default(),
        }
    }

    /// Create a context that can also run the operation's sub-programs.
    ///
    /// `subprograms` comes from
    /// [`crate::ErasedExecutionContext::prepared_subprograms`]. Running them needs
    /// `B = dyn ExecutionEngine`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_runtime::{
    ///     ExecutionEngine, ExtensionCacheStore, ExtensionExecutionContext, PreparedSubprograms,
    /// };
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut caches = ExtensionCacheStore::new();
    /// let context = ExtensionExecutionContext::<dyn ExecutionEngine>::with_subprograms(
    ///     &mut engine,
    ///     &mut caches,
    ///     PreparedSubprograms::default(),
    /// );
    /// assert_eq!(context.subprogram_count(), 0);
    /// ```
    pub fn with_subprograms(
        backend: &'a mut B,
        caches: &'a mut ExtensionCacheStore,
        subprograms: PreparedSubprograms,
    ) -> Self {
        Self {
            backend,
            caches,
            subprograms,
        }
    }

    /// Borrow the backend for non-mutating inspection.
    pub fn backend(&self) -> &B {
        self.backend
    }

    /// Borrow the backend mutably for extension execution.
    pub fn backend_mut(&mut self) -> &mut B {
        self.backend
    }

    /// Borrow the extension runtime cache store.
    pub fn caches(&self) -> &ExtensionCacheStore {
        self.caches
    }

    /// Borrow the extension runtime cache store mutably.
    pub fn caches_mut(&mut self) -> &mut ExtensionCacheStore {
        self.caches
    }

    /// Borrow backend and extension cache store as disjoint mutable parts.
    pub fn parts_mut(&mut self) -> (&mut B, &mut ExtensionCacheStore) {
        (self.backend, self.caches)
    }
}

impl<'e> ExtensionExecutionContext<'_, dyn ExecutionEngine + 'e> {
    /// Number of sub-programs the operation carries.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ExecutionEngine, ExtensionExecutionContext};
    ///
    /// fn has_operator(context: &ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>) -> bool {
    ///     context.subprogram_count() == 1
    /// }
    /// ```
    #[must_use]
    pub fn subprogram_count(&self) -> usize {
        self.subprograms.len()
    }

    /// Run sub-program `index` on this context's engine and extension caches,
    /// writing its outputs into `outputs`.
    ///
    /// `inputs` holds every input of the sub-program: its parameters, then its
    /// captures, which the operation received as operands after its own. They
    /// must be compact column-major host tensors with the dtypes and shapes the
    /// sub-program was prepared for. No engine or session is created, and each
    /// output is copied once from a pooled buffer. Nothing is written when an
    /// error is returned before the copy.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ExecutionEngine, ExtensionExecutionContext};
    /// use tenferro_tensor::{Tensor, TensorRead, TensorWrite};
    ///
    /// // One step of a fixed-point iteration: `next = callee(x)`.
    /// fn step(
    ///     context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
    ///     x: &Tensor,
    ///     next: &mut Tensor,
    /// ) -> tenferro_runtime::Result<()> {
    ///     context.run_subprogram_into(
    ///         0,
    ///         &[TensorRead::from_tensor(x)],
    ///         [TensorWrite::from_tensor(next)],
    ///     )
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] for an unknown
    /// `index` or for inputs or outputs whose number, dtype, shape or layout do
    /// not fit, [`crate::Error::Unsupported`] for an engine that does not
    /// complete launches inline, and otherwise the errors of the sub-program's
    /// operations.
    pub fn run_subprogram_into<'o>(
        &mut self,
        index: usize,
        inputs: &[TensorRead<'_>],
        outputs: impl IntoIterator<Item = TensorWrite<'o>>,
    ) -> crate::Result<()> {
        let callee = subprogram_run::callee(&self.subprograms, index)?;
        subprogram_run::run_into(self.backend, self.caches, callee, inputs, outputs)
    }

    /// Run sub-program `index` like [`Self::run_subprogram_into`] and return
    /// its outputs as new tensors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ExecutionEngine, ExtensionExecutionContext};
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// fn apply(
    ///     context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
    ///     x: &Tensor,
    /// ) -> tenferro_runtime::Result<Vec<Tensor>> {
    ///     context.run_subprogram(0, &[TensorRead::from_tensor(x)])
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] for an unknown
    /// `index` or for inputs that do not fit, and otherwise as
    /// [`Self::run_subprogram_into`].
    pub fn run_subprogram(
        &mut self,
        index: usize,
        inputs: &[TensorRead<'_>],
    ) -> crate::Result<Vec<Tensor>> {
        let callee = subprogram_run::callee(&self.subprograms, index)?;
        subprogram_run::run(self.backend, self.caches, callee, inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenferro_cpu::CpuEngine;
    use tenferro_tensor::{Engine, Tensor, TensorElementwise, TensorRead};

    use crate::ExtensionCacheSelector;

    #[test]
    fn context_accepts_a_caller_held_engine() {
        let mut engine = CpuEngine::serial();
        let mut caches = ExtensionCacheStore::new();

        let mut context = ExtensionExecutionContext::new(&mut engine, &mut caches);
        let _: &dyn Engine = context.backend();
        let lhs = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
        let rhs = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap();
        let output = context
            .backend_mut()
            .add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
            .unwrap();

        assert_eq!(output.as_slice::<f64>().unwrap(), &[4.0, 6.0]);
        assert_eq!(
            context.caches().stats(ExtensionCacheSelector::All).entries,
            0
        );

        let (_, caches) = context.parts_mut();
        assert_eq!(caches.stats(ExtensionCacheSelector::All).entries, 0);
    }
}
