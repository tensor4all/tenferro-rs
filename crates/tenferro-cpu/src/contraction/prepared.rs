//! A fixed-layout binary contraction prepared once and replayed on borrowed
//! host buffers (tenferro-rs#2705).
//!
//! [`PreparedDot`] keeps the provider plan together with the layouts it was
//! prepared for. A replay validates the *current* buffer spans against those
//! layouts, then calls the provider plan directly: no erased view construction,
//! no layout or axis re-validation, and no plan-cache lookup. Several products
//! can run inside one [`crate::CpuEngine::with_exec`] entry through
//! [`PreparedDot::execute_in`], and the caller's engine and thread budget are
//! used as is.

use super::{plan_config, Layout, LowerContractionError};
use cpueinsum::tcontract::api::{DotGeneral, Problem};
use cpueinsum::{BinaryPlan, Exec, SliceAccumulationSource};
use std::sync::Arc;
use tenferro_tensor::DotGeneralConfig;
use threadteam::HostClass;

const OP: &str = "PreparedDot";

/// A strided layout over a host buffer: lengths, element strides and the offset
/// of element `[0, ..., 0]`.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::DotLayout;
///
/// // A 2x3 column-major matrix, built two equivalent ways.
/// assert_eq!(DotLayout::col_major(&[2, 3]), DotLayout::new(&[2, 3], &[1, 2], 0));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DotLayout {
    dims: Vec<usize>,
    strides: Vec<isize>,
    offset: isize,
}

impl DotLayout {
    /// A layout from explicit lengths, strides and offset.
    pub fn new(dims: &[usize], strides: &[isize], offset: isize) -> Self {
        Self {
            dims: dims.to_vec(),
            strides: strides.to_vec(),
            offset,
        }
    }

    /// A dense column-major layout with zero offset.
    pub fn col_major(dims: &[usize]) -> Self {
        let mut strides = Vec::with_capacity(dims.len());
        let mut next = 1isize;
        for &d in dims {
            strides.push(next);
            next = next.saturating_mul(d.max(1) as isize);
        }
        Self::new(dims, &strides, 0)
    }

    /// Inclusive `(min, max)` element index this layout touches, or `None` for an
    /// empty layout (some length is zero).
    fn span(&self) -> Option<(i128, i128)> {
        if self.dims.contains(&0) {
            return None;
        }
        let (mut lo, mut hi) = (self.offset as i128, self.offset as i128);
        for (&d, &s) in self.dims.iter().zip(&self.strides) {
            let reach = (d as i128 - 1) * s as i128;
            if reach < 0 {
                lo += reach;
            } else {
                hi += reach;
            }
        }
        Some((lo, hi))
    }

    fn check(&self, role: &str, len: usize) -> crate::Result<()> {
        let Some((lo, hi)) = self.span() else {
            return Ok(());
        };
        if lo < 0 || hi >= len as i128 {
            return Err(crate::Error::runtime_state(
                OP,
                format!("{role} buffer of {len} elements does not cover its prepared layout (indices {lo}..={hi})"),
            ));
        }
        Ok(())
    }

    fn lower(&self) -> Layout {
        Layout::new(&self.dims, &self.strides, self.offset)
    }
}

/// A binary contraction prepared for fixed operand and output layouts.
///
/// The plan is immutable and shared by clone. Replaying it on different buffers
/// of the same layout gives the result of an ordinary dot with these layouts.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::{CpuEngine, DotLayout, PreparedDot};
/// use tenferro_tensor::DotGeneralConfig;
///
/// let mut engine = CpuEngine::serial();
/// let layout = DotLayout::col_major(&[2, 2]);
/// let config = DotGeneralConfig {
///     lhs_contracting_dims: [1usize].as_slice().into(),
///     rhs_contracting_dims: [0usize].as_slice().into(),
///     lhs_batch_dims: Default::default(),
///     rhs_batch_dims: Default::default(),
/// };
/// let plan = engine.with_exec(|exec| {
///     PreparedDot::<f64>::new(exec, layout.clone(), layout.clone(), layout, &config)
/// })??;
/// let (g, x) = ([1.0, 0.0, 0.0, 1.0], [1.0, 2.0, 3.0, 4.0]);
/// let mut out = [0.0; 4];
/// plan.execute(&mut engine, 1.0, &g, &x, 0.0, &mut out)?;
/// assert_eq!(out, x);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub struct PreparedDot<T: cpueinsum::Scalar> {
    plan: Arc<BinaryPlan<T>>,
    lhs: DotLayout,
    rhs: DotLayout,
    out: DotLayout,
    budget: usize,
}

impl<T: cpueinsum::Scalar> Clone for PreparedDot<T> {
    fn clone(&self) -> Self {
        Self {
            plan: Arc::clone(&self.plan),
            lhs: self.lhs.clone(),
            rhs: self.rhs.clone(),
            out: self.out.clone(),
            budget: self.budget,
        }
    }
}

impl<T: cpueinsum::Scalar> PreparedDot<T> {
    /// Prepare `lhs x rhs -> out` under `config` for the thread budget of `exec`.
    ///
    /// Preparation validates the layouts and axes once and builds the provider
    /// plan; it is the cost reported separately from warmed replay.
    ///
    /// # Errors
    ///
    /// Returns a typed error when a layout or the dot configuration is invalid or
    /// the provider declines the problem.
    pub fn new(
        exec: &Exec<'_>,
        lhs: DotLayout,
        rhs: DotLayout,
        out: DotLayout,
        config: &DotGeneralConfig,
    ) -> crate::Result<Self> {
        let budget = exec.budget();
        let spec = |layout: &DotLayout| layout.lower().spec();
        let dot = DotGeneral::new(
            &config.lhs_contracting_dims,
            &config.rhs_contracting_dims,
            &config.lhs_batch_dims,
            &config.rhs_batch_dims,
        );
        let problem = Problem::from_dot_general(
            <T as cpueinsum::tcontract::api::Scalar>::STORAGE,
            spec(&lhs)?,
            spec(&rhs)?,
            spec(&out)?,
            &dot,
        )
        .map_err(|error| error.into_crate_error(OP))?;
        let plan = BinaryPlan::<T>::new(&problem, &plan_config(HostClass::detect(), budget))
            .map_err(|error| error.into_crate_error(OP))?;
        Ok(Self {
            plan: Arc::new(plan),
            lhs,
            rhs,
            out,
            budget,
        })
    }

    /// Replay `out = alpha * lhs x rhs + beta * out` on borrowed buffers inside an
    /// already entered execution session.
    ///
    /// The spans of all three buffers are checked against the prepared layouts
    /// before anything is written. `exec` must have the thread budget the plan
    /// was prepared for.
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::RuntimeState`] when a buffer does not
    /// cover its prepared layout or `exec` has a different thread budget than the
    /// plan was prepared for. Any other provider failure is
    /// [`tenferro_tensor::Error::BackendSource`] carrying the `cpueinsum` source,
    /// or [`tenferro_tensor::Error::Unsupported`] when the provider declines.
    pub fn execute_in(
        &self,
        exec: &mut Exec<'_>,
        alpha: T,
        lhs: &[T],
        rhs: &[T],
        beta: T,
        out: &mut [T],
    ) -> crate::Result<()> {
        if exec.budget() != self.budget {
            return Err(crate::Error::runtime_state(
                OP,
                format!(
                    "prepared for a thread budget of {}, replayed with {}",
                    self.budget,
                    exec.budget()
                ),
            ));
        }
        self.lhs.check("lhs", lhs.len())?;
        self.rhs.check("rhs", rhs.len())?;
        self.out.check("out", out.len())?;
        #[cfg(any(test, feature = "route-report"))]
        super::record_dot_route(&self.plan);
        let result = self.plan.execute_slices_accum(
            exec,
            alpha,
            (lhs, self.lhs.offset),
            (rhs, self.rhs.offset),
            beta,
            SliceAccumulationSource::Output,
            (out, self.out.offset),
        );
        #[cfg(any(test, feature = "route-report"))]
        if let Ok(route) = &result {
            super::record_execution_route(*route);
        }
        result
            .map(|_| ())
            .map_err(|error| error.into_crate_error(OP))
    }

    /// One replay through the engine's own session entry.
    ///
    /// # Errors
    ///
    /// Returns the [`tenferro_tensor::Error::RuntimeState`] failures of
    /// [`PreparedDot::execute_in`], and the engine's entry refusal when the
    /// engine is broken or already entered (see [`crate::CpuEngine::with_exec`]).
    pub fn execute(
        &self,
        engine: &mut crate::CpuEngine,
        alpha: T,
        lhs: &[T],
        rhs: &[T],
        beta: T,
        out: &mut [T],
    ) -> crate::Result<()> {
        engine.with_exec(|exec| self.execute_in(exec, alpha, lhs, rhs, beta, out))?
    }
}
