//! Elementwise, analytic, conversion, contraction, reduction, softmax,
//! normalization and random operations for the validated route.
//!
//! Stage 2 exposes the elementwise work as one [`Map`] operation without
//! fusion, and the reduction, softmax and row-normalization families as
//! separate primitive operations. It covers the elementwise, analytic, scalar,
//! reduction, softmax and normalization names of the frozen core capability
//! inventory, plus the checked [`Convert`] and explicit [`Cast`] conversions.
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

mod analytic;
pub mod cast;
mod contraction;
mod host;
mod map;
mod norm;
mod random;
mod reduce;
mod softmax;
pub mod support;

pub use cast::{can_convert_dtype, promote_dtype, Cast, Convert};
pub use contraction::{DotGeneral, MatMul};
pub use map::{BinaryOp, CompareDir, FillOp, Map, MapOp, TernaryOp, UnaryOp};
pub use norm::Norm;
pub use random::{Random, RandomOp, RngAlgorithm};
pub use reduce::{Reduce, ReduceKind};
pub use softmax::Softmax;
