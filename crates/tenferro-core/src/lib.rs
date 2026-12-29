//! Backend-independent building blocks for the one-route tensor design.
//!
//! ```
//! use tenferro_core::layout::Layout;
//! assert_eq!(Layout::compact(&[2, 3])?.strides(), &[1, 2]);
//! # Ok::<(), tenferro_core::layout::LayoutError>(())
//! ```

pub mod engine;
pub mod layout;
pub mod op;
pub mod storage;
pub mod target;
pub mod tensor;
