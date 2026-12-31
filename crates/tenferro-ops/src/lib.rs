//! Elementwise, analytic, conversion and contraction operations for the
//! validated route.
//!
//! Stage 2 exposes the elementwise work as one [`Map`] operation without
//! fusion. It covers the elementwise, analytic and scalar operations of the
//! frozen core capability inventory, plus the checked [`Convert`] and explicit
//! [`Cast`] conversions. Conversions use the checked cast table of
//! `strided-kernel`. Contractions are [`DotGeneral`] and rank-2 [`MatMul`] on
//! the host `cpueinsum`/`tcontract` route.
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
pub mod support;

pub use cast::{can_convert_dtype, promote_dtype, Cast, Convert};
pub use contraction::{DotGeneral, MatMul};
pub use map::{BinaryOp, CompareDir, FillOp, Map, MapOp, TernaryOp, UnaryOp};
