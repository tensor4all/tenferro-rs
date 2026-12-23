//! Experimental StableHLO lowering and runtime PJRT plugin loading for tenferro.
//!
//! This crate is an optional peer executor over `tenferro-runtime`
//! [`SemanticProgram`](tenferro_runtime::program::SemanticProgram) values. It does not
//! implement `Engine` and it does not change native CPU, CUDA, or
//! WebGPU execution.
//!
//! # Examples
//!
//! ```
//! use tenferro_runtime::{TraceContext, GraphCompiler, TracedTensor};
//! use tenferro_xla::lower_compiled_to_stablehlo;
//!
//! let trace = TraceContext::new();
//! let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
//! let y = (&x + &x).unwrap();
//! let mut compiler = GraphCompiler::new();
//! let program = compiler.compile(&[&y], &[]).unwrap();
//! let module = lower_compiled_to_stablehlo(&program).unwrap();
//! assert!(module.as_str().contains("stablehlo.add"));
//! ```

mod error;
mod executor;
pub mod kernel_count;
mod layout;
mod lowering;
mod stablehlo;

#[cfg(feature = "pjrt")]
mod pjrt;

pub use error::{Error, Result};
#[cfg(feature = "pjrt")]
pub use executor::XlaExecutable;
pub use executor::{XlaExecutor, XlaExecutorOptions};
#[cfg(feature = "pjrt")]
pub use pjrt::PjrtPlugin;
pub use stablehlo::{StableHloModule, StableHloModuleFingerprint};

/// Environment variable used for the default PJRT plugin path.
///
/// # Examples
///
/// ```
/// use tenferro_xla::TENFERRO_PJRT_PLUGIN_ENV;
///
/// assert_eq!(TENFERRO_PJRT_PLUGIN_ENV, "TENFERRO_PJRT_PLUGIN");
/// ```
pub const TENFERRO_PJRT_PLUGIN_ENV: &str = "TENFERRO_PJRT_PLUGIN";

/// Environment variable used for a GPU-specific PJRT plugin path.
///
/// # Examples
///
/// ```
/// use tenferro_xla::TENFERRO_PJRT_GPU_PLUGIN_ENV;
///
/// assert_eq!(TENFERRO_PJRT_GPU_PLUGIN_ENV, "TENFERRO_PJRT_GPU_PLUGIN");
/// ```
pub const TENFERRO_PJRT_GPU_PLUGIN_ENV: &str = "TENFERRO_PJRT_GPU_PLUGIN";

/// Lower a static-shaped graph program to StableHLO MLIR text.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TraceContext, GraphCompiler, TracedTensor};
/// use tenferro_xla::lower_to_stablehlo;
///
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![1], vec![3.0_f64]).unwrap();
/// let mut compiler = GraphCompiler::new();
/// let y = x.neg().unwrap();
/// let program = compiler.compile(&[&y], &[]).unwrap();
/// let module = lower_to_stablehlo(program.program()).unwrap();
/// assert!(module.as_str().contains("stablehlo.negate"));
/// ```
///
/// # Errors
///
/// Returns `Error::UnsupportedDType`, `Error::UnsupportedOp`, or
/// `Error::NonStaticShape` for unsupported graph content, and
/// `Error::InvalidProgram` for inconsistent graph metadata.
pub fn lower_to_stablehlo(
    program: &tenferro_runtime::program::SemanticProgram,
) -> Result<StableHloModule> {
    lowering::lower_to_stablehlo(program)
}

/// Lower a compiled graph to StableHLO MLIR text.
///
/// This is the preferred public lowering boundary for graph users. It consumes
/// the backend-neutral [`CompiledGraph`](tenferro_runtime::CompiledGraph) view
/// directly and does not route through native [`Runtime`](tenferro_runtime::Runtime)
/// execution staging.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TraceContext, GraphCompiler, TracedTensor};
/// use tenferro_xla::lower_compiled_to_stablehlo;
///
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![1], vec![3.0_f64]).unwrap();
/// let mut compiler = GraphCompiler::new();
/// let y = x.neg().unwrap();
/// let program = compiler.compile(&[&y], &[]).unwrap();
/// let module = lower_compiled_to_stablehlo(&program).unwrap();
/// assert!(module.as_str().contains("stablehlo.negate"));
/// ```
///
/// # Errors
///
/// Returns `Error::UnsupportedDType`, `Error::UnsupportedOp`, or
/// `Error::NonStaticShape` for unsupported graph content, and
/// `Error::InvalidProgram` for inconsistent graph metadata.
pub fn lower_compiled_to_stablehlo(
    program: &tenferro_runtime::CompiledGraph,
) -> Result<StableHloModule> {
    lowering::lower_to_stablehlo(program.program())
}
