//! Backend-independent building blocks for the one-route tensor design.
//!
//! An operation has one kernel per device and one entry. A caller-owned
//! [`engine::Engine`] executes an [`op::Op`] on [`tensor::Tensor`]s:
//!
//! ```
//! use tenferro_core::{
//!     engine::{Device, Engine},
//!     op::{apply, Call, Error, Meta, Metas, Op, Shapes},
//!     tensor::Tensor,
//! };
//!
//! struct Host;
//! impl Device for Host {}
//!
//! #[derive(Debug)]
//! struct Double;
//!
//! impl Op for Double {
//!     fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
//!         let [x] = x else { return Err(Error::Shape) };
//!         y.push(x.clone());
//!         Ok(())
//!     }
//!     fn run(&self, call: Call<'_>) -> Result<(), Error> {
//!         let (_, x, y) = call.open(self)?;
//!         y[0].load(x[0], |values: &mut [f64]| {
//!             values.iter_mut().for_each(|v| *v *= 2.0);
//!             Ok(())
//!         })
//!     }
//! }
//!
//! let x = Tensor::new([2], &[1.0, 2.0])?;
//! let y = apply(&Double, &mut Engine::new(Host), [&x])?;
//! assert_eq!(y.map()?.host::<f64>()?.data(), &[2.0, 4.0]);
//! # Ok::<(), Error>(())
//! ```

mod combine;
pub mod engine;
mod entry;
mod erased;
mod error;
mod inline;
mod lane;
pub mod layout;
pub mod op;
mod plan;
mod scratch;
mod shapes;
pub mod storage;
pub mod target;
pub mod tensor;
mod transfer;
