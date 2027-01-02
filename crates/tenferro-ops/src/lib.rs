//! Elementwise, analytic, conversion, contraction, reduction, softmax,
//! normalization, structural, indexing, dynamic-extent and random operations
//! for the validated route.
//!
//! Stage 2 exposes the elementwise work as one [`Map`] operation without
//! fusion, and the reduction, softmax and row-normalization families as
//! separate primitive operations. It covers the elementwise, analytic, scalar,
//! reduction, softmax, normalization, structural, indexing and dynamic-extent
//! names of the frozen core capability inventory, plus the checked [`Convert`]
//! and explicit [`Cast`] conversions.
//! Conversions use the checked cast table of `strided-kernel`. Contractions are
//! [`DotGeneral`] and rank-2 [`MatMul`] on the host `cpueinsum`/`tcontract`
//! route. The counter-based random primitives are one [`Random`] operation with
//! a [`RandomOp`] payload; they read a fixed key and write a fresh compact
//! result.
//!
//! ```
//! use tenferro_core::op::apply;
//! use tenferro_core::tensor::Tensor;
//! use tenferro_cpu::one_route::serial;
//! use tenferro_route_ops::{BinaryOp, Map};
//!
//! let x = Tensor::new([2], &[1.0_f64, 2.0])?;
//! let y = Tensor::new([2], &[3.0_f64, 4.0])?;
//! let out = apply(&Map::binary(BinaryOp::Add), &mut serial(), [&x, &y])?;
//! assert_eq!(out.map()?.host::<f64>()?.data(), &[4.0, 6.0]);
//! # Ok::<(), tenferro_core::op::Error>(())
//! ```

/// Calls a generic helper for each built-in dtype.
macro_rules! dispatch_dtype {
    ($dtype:expr, $func:ident $(, $arg:expr)* $(,)?) => {
        match $dtype {
            DType::F32 => $func::<f32>($($arg),*),
            DType::F64 => $func::<f64>($($arg),*),
            DType::I32 => $func::<i32>($($arg),*),
            DType::I64 => $func::<i64>($($arg),*),
            DType::Bool => $func::<bool>($($arg),*),
            DType::C32 => $func::<num_complex::Complex32>($($arg),*),
            DType::C64 => $func::<num_complex::Complex64>($($arg),*),
            _ => Err(Error::Unsupported),
        }
    };
}

/// Maps a host view and calls a generic helper with its typed descriptor.
macro_rules! dispatch_view {
    ($view:expr, $func:ident $(, $arg:expr)* $(,)?) => {{
        let view = $view;
        match view.dtype() {
            DType::F32 => {
                let guard = view.map()?;
                let raw = guard.host::<f32>()?;
                $func::<f32>(raw $(, $arg)*)
            }
            DType::F64 => {
                let guard = view.map()?;
                let raw = guard.host::<f64>()?;
                $func::<f64>(raw $(, $arg)*)
            }
            DType::I32 => {
                let guard = view.map()?;
                let raw = guard.host::<i32>()?;
                $func::<i32>(raw $(, $arg)*)
            }
            DType::I64 => {
                let guard = view.map()?;
                let raw = guard.host::<i64>()?;
                $func::<i64>(raw $(, $arg)*)
            }
            DType::Bool => {
                let guard = view.map()?;
                let raw = guard.host::<bool>()?;
                $func::<bool>(raw $(, $arg)*)
            }
            DType::C32 => {
                let guard = view.map()?;
                let raw = guard.host::<num_complex::Complex32>()?;
                $func::<num_complex::Complex32>(raw $(, $arg)*)
            }
            DType::C64 => {
                let guard = view.map()?;
                let raw = guard.host::<num_complex::Complex64>()?;
                $func::<num_complex::Complex64>(raw $(, $arg)*)
            }
            _ => Err(Error::Unsupported),
        }
    }};
}

mod analytic;
pub mod cast;
mod contraction;
mod dynamic;
mod host;
mod indexing;
mod map;
mod neg_softmax_tanh;
mod norm;
#[cfg(feature = "path-counters")]
pub mod path_counters;
#[cfg(not(feature = "path-counters"))]
mod path_counters;
mod random;
mod reduce;
mod softmax;
mod structural;
pub mod support;

pub use cast::{can_convert_dtype, promote_dtype, Cast, Convert};
pub use contraction::{DotGeneral, MatMul};
pub use dynamic::{DynamicTruncate, PadToMatch};
pub use indexing::{
    DynamicSlice, DynamicUpdateSlice, Gather, IndexSelect, Scatter, TakeAlongAxis, TakeAxis,
    TakeBlock, TakeCols, TakeRows,
};
pub use map::{BinaryOp, CompareDir, FillOp, Map, MapOp, TernaryOp, UnaryOp};
pub use neg_softmax_tanh::NegSoftmaxTanh;
pub use norm::Norm;
pub use random::{Random, RandomOp, RngAlgorithm};
pub use reduce::{Reduce, ReduceKind};
pub use softmax::Softmax;
pub use structural::{
    BroadcastInDim, Concatenate, EmbedDiag, ExpandDims, ExtractDiag, MoveAxis, Pad, Reshape,
    Reverse, Slice, SliceAxis, Squeeze, Stack, Transpose, Tril, Triu,
};
