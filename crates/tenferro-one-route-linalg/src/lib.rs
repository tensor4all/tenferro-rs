//! Factorisations and solves for the validated route, on the host.
//!
//! Every op here takes batches: the first two axes are those of the matrices,
//! and all others count matrices. Elements are `f32`, `f64`, `Complex32` or
//! `Complex64`. The numerical work and the loop over the batch are those of
//! [`tlinalg`]; this crate has the shape rules, the reading of strided and
//! conjugated operands, and the results for matrices without elements.
//!
//! [`Det`], [`Slogdet`], [`Inv`], [`Pinv`], [`Lstsq`], [`Norm`] and [`Outer`] are
//! not ops of the provider. They are built here from its factorisations, and from
//! the reductions and products of the crates below it. [`Norm`] and [`Outer`]
//! take other shapes than batches of matrices.
//!
//! ```
//! use tenferro_core::{op::{apply, apply_outputs}, tensor::Tensor};
//! use tenferro_one_route_linalg::{Qr, TriangularSolve, Uplo};
//!
//! // Factor a tall matrix.
//! let mut engine = tenferro_cpu::one_route::serial();
//! let a = Tensor::new([3, 2], &[1.0, 1.0, 1.0, 0.0, 1.0, 2.0])?;
//! let qr = apply_outputs(&Qr::default(), &mut engine, [&a])?;
//! assert_eq!(qr[0].layout().dims(), [3, 2]);
//!
//! // Solve with the triangular factor.
//! let op = TriangularSolve { uplo: Uplo::Upper, ..Default::default() };
//! let x = apply(&op, &mut engine, [&qr[1], &qr[1]])?;
//! assert!((x.map()?.host::<f64>()?.data()[0] - 1.0).abs() < 1e-12);
//! # Ok::<(), tenferro_core::op::Error>(())
//! ```

mod derived;
mod eig;
mod error;
mod householder;
mod kernel;
mod lu;
mod norm;
mod options;
mod outer;
mod product;
mod qr;
mod solve;
mod spectral;

pub use derived::{Det, Inv, Lstsq, Pinv, Slogdet};
pub use eig::{Eig, Eigvals};
pub use error::LinalgError;
pub use householder::HouseholderQr;
pub use lu::{FullPivLu, FullPivLuSolve, FullPivLuTruncated, Lu};
pub use norm::{Norm, NormOrd};
pub use options::{Diag, MatOp, QrGauge, Side, SvdShape, Uplo, VectorGauge};
pub use outer::Outer;
pub use qr::{Qr, RankRevealingQr};
pub use solve::{Cholesky, Solve, TriangularSolve};
pub use spectral::{Eigh, Eigvalsh, Svd, Svdvals};
