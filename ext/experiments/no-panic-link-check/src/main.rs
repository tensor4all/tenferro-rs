//! Isolated link-time no-panic experiment for the tensor metadata arithmetic
//! in `crates/tenferro-tensor-core/src/shape_count.rs` (#3243).
//!
//! The shipped module is self-contained and is included unchanged. Select one
//! target function at compile time via a Cargo feature so that a deliberately
//! panicking control cannot affect the safe builds:
//!
//! - `safe-product`: `checked_product`
//! - `safe-count`: `checked_logical_element_count`
//! - `control-product`: same loop with a reachable panicking callee

#[allow(dead_code)]
#[path = "../../../../crates/tenferro-tensor-core/src/shape_count.rs"]
mod shape_count;

#[cfg(all(feature = "safe-product", feature = "safe-count"))]
compile_error!("select at most one target feature");
#[cfg(all(feature = "safe-product", feature = "control-product"))]
compile_error!("select at most one target feature");
#[cfg(all(feature = "safe-count", feature = "control-product"))]
compile_error!("select at most one target feature");

use no_panic::no_panic;

#[cfg(feature = "safe-product")]
#[no_panic]
fn measured_checked_product(shape: &[usize]) -> Option<usize> {
    shape_count::checked_product(shape)
}

#[cfg(feature = "safe-count")]
#[no_panic]
fn measured_checked_logical_element_count(shape: &[usize]) -> Option<usize> {
    shape_count::checked_logical_element_count(shape)
}

#[cfg(feature = "control-product")]
#[inline(never)]
fn panicking_callee(extent: usize) -> usize {
    if extent == usize::MAX {
        panic!("control: deliberately panicking callee");
    }
    extent
}

#[cfg(feature = "control-product")]
#[no_panic]
fn control_checked_product(shape: &[usize]) -> Option<usize> {
    let mut product = 1usize;
    for &extent in shape {
        let extent = panicking_callee(extent);
        product = product.checked_mul(extent)?;
    }
    Some(product)
}

fn parse_shape() -> Vec<usize> {
    std::env::args()
        .skip(1)
        .map(|arg| {
            arg.parse::<usize>()
                .unwrap_or_else(|_| panic!("invalid extent: {arg}"))
        })
        .collect()
}

fn main() {
    let shape = parse_shape();

    #[cfg(feature = "safe-product")]
    println!("checked_product={:?}", measured_checked_product(&shape));

    #[cfg(feature = "safe-count")]
    println!(
        "checked_logical_element_count={:?}",
        measured_checked_logical_element_count(&shape)
    );

    #[cfg(feature = "control-product")]
    println!("control={:?}", control_checked_product(&shape));
}
