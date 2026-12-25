//! Reuse CPU destinations for row scaling and solving, with an allocating reduction.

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
    let mut x = TypedTensor::from_vec_col_major(vec![2, 1], vec![f64::NAN; 2])?;

    for weight in &weights {
        samples.mul_into(weight, &mut engine, Dest::overwrite(&mut scaled))?;
        // Reduce over columns, retaining a column matrix for the solve.
        let rhs = scaled.reduce_sum_keepdims(Some(&[1]), &mut engine)?;
        a.solve_into(&rhs, &mut engine, Dest::overwrite(&mut x))?;

        // Allocating reference and independent residual; not part of the reuse path.
        let expected_rhs = samples
            .mul(weight, &mut engine)?
            .reduce_sum_keepdims(Some(&[1]), &mut engine)?;
        let expected = a.solve(&expected_rhs, &mut engine)?;
        let ax = a.matmul(&x, &mut engine)?;
        for (got, want) in x.host_data()?.iter().zip(expected.host_data()?) {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()));
        }
        for (got, want) in ax.host_data()?.iter().zip(expected_rhs.host_data()?) {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()));
        }
    }
    println!("Both solve iterations match the allocating reference and pass the residual check.");
    Ok(())
}
