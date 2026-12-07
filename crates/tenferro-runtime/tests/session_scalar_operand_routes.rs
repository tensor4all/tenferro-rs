//! The session composites hand a constant operand to the engine as a host scalar
//! when the constant's dtype and shape fit the tensor operand (`binary`, `select`).

use tenferro_cpu::CpuEngine;
use tenferro_runtime::{CoreOps, TypedTensor};

#[test]
fn masked_softmax_with_a_full_shape_mask_takes_the_scalar_select_route(
) -> tenferro_runtime::Result<()> {
    // The mask has the operand's shape, so the `-inf` fill is a host-scalar branch.
    let x =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![0.5, -1.0, 2.0, 0.0, 1.5, -0.5])?;
    let mask = TypedTensor::<bool>::from_vec_col_major(
        vec![2, 3],
        vec![true, true, false, true, true, true],
    )?;
    let mut engine = CpuEngine::serial();

    let y = x.masked_softmax(&mask, 1, &mut engine)?;

    assert_eq!(y.shape(), &[2, 3]);
    let values = y.as_slice()?.to_vec();
    // Masked entry (row 0, column 1) is exactly zero; every row sums to one.
    assert_eq!(values[2], 0.0);
    for row in 0..2 {
        let sum: f64 = (0..3).map(|col| values[row + 2 * col]).sum();
        assert!((sum - 1.0).abs() < 1e-12, "row {row} sums to {sum}");
    }
    Ok(())
}

#[test]
fn concrete_activations_run_through_the_session_composites() -> tenferro_runtime::Result<()> {
    let x =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![-2.0, -0.5, 0.0, 0.5, 1.0, 3.0])?;
    let mask = TypedTensor::<bool>::from_vec_col_major(
        vec![2, 3],
        vec![true, true, false, true, true, true],
    )?;
    let mut engine = CpuEngine::serial();

    let sigmoid = x.sigmoid(&mut engine)?;
    let softplus = x.softplus(&mut engine)?;
    let silu = x.silu(&mut engine)?;
    let gelu = x.gelu(&mut engine)?;
    let gelu_tanh = x.gelu_tanh(&mut engine)?;
    let log_softmax = x.log_softmax(1, &mut engine)?;
    let masked = x.masked_log_softmax(&mask, 1, &mut engine)?;

    let at_zero = 2; // x[0, 1] == 0.0
    assert!((sigmoid.as_slice()?[at_zero] - 0.5).abs() < 1e-12);
    assert!((softplus.as_slice()?[at_zero] - 2f64.ln()).abs() < 1e-12);
    assert_eq!(silu.as_slice()?[at_zero], 0.0);
    assert!(gelu.as_slice()?[at_zero].abs() < 1e-12);
    assert!(gelu_tanh.as_slice()?[at_zero].abs() < 1e-12);
    let log_probs = log_softmax.as_slice()?;
    for row in 0..2 {
        let total: f64 = (0..3).map(|col| log_probs[row + 2 * col].exp()).sum();
        assert!((total - 1.0).abs() < 1e-12, "row {row} sums to {total}");
    }
    assert_eq!(masked.shape(), &[2, 3]);
    Ok(())
}

#[test]
fn the_mean_of_an_empty_axis_is_a_nan_constant_uploaded_at_the_end() -> tenferro_runtime::Result<()>
{
    let x = TypedTensor::<f64>::from_vec_col_major(vec![0, 2], vec![])?;
    let mut engine = CpuEngine::serial();

    // The composite's result is a host constant: scalar, then broadcast to `[2]`.
    let all = x.reduce_mean(None, &mut engine)?;
    let columns = x.reduce_mean(Some(&[0]), &mut engine)?;

    assert_eq!(all.shape(), &[] as &[usize]);
    assert!(all.as_slice()?[0].is_nan());
    assert_eq!(columns.shape(), &[2]);
    assert!(columns.as_slice()?.iter().all(|v| v.is_nan()));
    Ok(())
}
