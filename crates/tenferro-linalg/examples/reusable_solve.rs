//! Reuse CPU destinations for row scaling, reduction and solving.
//!
//! Run from the repository root:
//!
//! ```text
//! cargo run -p tenferro-linalg --example reusable_solve
//! ```
//!
//! The caller owns the scaled matrix, RHS column and solution buffers. The
//! reduction destination is still a materialize-and-copy route inside
//! `reduce_sum_keepdims_into`, and provider LU scratch is separate from these
//! buffers; `solve_into` writes the compact column-major solution directly.

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Dest, TypedTensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = CpuEngine::serial();
    let a = TypedTensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 1.0, 1.0, 3.0])?;
    let samples = TypedTensor::from_vec_col_major(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let weights = [
        TypedTensor::from_vec_col_major(vec![2, 1], vec![0.5, 2.0])?,
        TypedTensor::from_vec_col_major(vec![2, 1], vec![2.0, -0.5])?,
    ];
    let mut scaled = TypedTensor::from_vec_col_major(vec![2, 3], vec![f64::NAN; 6])?;
    let mut rhs = TypedTensor::from_vec_col_major(vec![2, 1], vec![f64::NAN; 2])?;
    let mut x = TypedTensor::from_vec_col_major(vec![2, 1], vec![f64::NAN; 2])?;

    for weight in &weights {
        samples.mul_into(weight, &mut engine, Dest::overwrite(&mut scaled))?;
        // Reduce over columns, retaining a column matrix for the solve.
        scaled.reduce_sum_keepdims_into(Some(&[1]), &mut engine, Dest::overwrite(&mut rhs))?;
        a.solve_into(&rhs, &mut engine, Dest::overwrite(&mut x))?;

        // Allocating references and independent residual; not part of the reuse path.
        let expected_scaled = samples.mul(weight, &mut engine)?;
        let expected_rhs = expected_scaled.reduce_sum_keepdims(Some(&[1]), &mut engine)?;
        let expected = a.solve(&expected_rhs, &mut engine)?;
        let ax = a.matmul(&x, &mut engine)?;
        for (got, want) in scaled.host_data()?.iter().zip(expected_scaled.host_data()?) {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()));
        }
        for (got, want) in rhs.host_data()?.iter().zip(expected_rhs.host_data()?) {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()));
        }
        for (got, want) in x.host_data()?.iter().zip(expected.host_data()?) {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()));
        }
        for (got, want) in ax.host_data()?.iter().zip(expected_rhs.host_data()?) {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()));
        }
    }
    println!(
        "Both solve iterations reuse the caller-owned buffers, match the allocating reference, \
         and pass the residual check."
    );
    Ok(())
}
