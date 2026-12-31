use super::{Append, ApplyQ, Factor, FromFactors, HouseholderQr, QColumns, R};
use crate::options::QrGauge;
use tenferro_core::{
    op::{apply_outputs, run_into, run_into_with_modes, Error, Op},
    target::{Coeff, TargetMode},
    tensor::Tensor,
};

#[test]
fn a_consumed_matrix_becomes_the_state_in_place() {
    let mut engine = tenferro_cpu::one_route::serial();
    let address = |x: &Tensor| x.map().unwrap().host::<f64>().unwrap().ptr();
    let a = Tensor::new([3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0]).unwrap();
    let a = a.into_dyn();
    let before = address(&a);
    let qr = HouseholderQr::factor(&mut engine, a).unwrap();
    assert_eq!(address(&qr.packed), before);
    assert_eq!((engine.usage().packed, engine.usage().staged), (0, 0));
}

/// The ops of the state are private, so the test of the public ops in
/// `tests/entry.rs` does not reach them.
#[test]
fn a_combine_mode_is_refused_before_any_destination_changes() {
    fn check(op: &impl Op, inputs: &[&Tensor]) {
        let mut engine = tenferro_cpu::one_route::serial();
        let data = |y: &Tensor| y.map().unwrap().host::<f64>().unwrap().data().to_vec();
        let mut into = apply_outputs(op, &mut engine, inputs.iter().copied()).unwrap();
        let before: Vec<_> = into.iter().map(data).collect();
        for output in 0..into.len() {
            let mut modes = vec![TargetMode::Overwrite; into.len()];
            modes[output] = TargetMode::Combine {
                alpha: Coeff::real(2.0),
                beta: Coeff::real(1.0),
            };
            let inputs = inputs.iter().copied();
            let result = run_into_with_modes(op, &mut engine, inputs, &mut into, &modes);
            assert!(
                matches!(result, Err(Error::Unsupported)),
                "{op:?}: {result:?}"
            );
            assert_eq!(into.iter().map(data).collect::<Vec<_>>(), before, "{op:?}");
        }
        run_into(op, &mut engine, inputs.iter().copied(), &mut into).unwrap();
        assert_eq!(into.iter().map(data).collect::<Vec<_>>(), before, "{op:?}");
    }
    let new = |dims: [usize; 2], values: &[f64]| Tensor::new(dims, values).unwrap().into_dyn();
    let a = &new([3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0]);
    let block = &new([3, 1], &[1.0, -1.0, 2.0]);
    let state = apply_outputs(&Factor, &mut tenferro_cpu::one_route::serial(), [a]).unwrap();
    let (packed, coefficients) = (&state[0], &state[1]);
    let gauge = QrGauge::PositiveDiagonal;
    let columns = QColumns {
        start: 0,
        end: 3,
        gauge,
    };
    check(&Factor, &[a]);
    check(&FromFactors, &[a, &new([2, 2], &[1.0, 0.0, 2.0, 3.0])]);
    check(&Append, &[packed, coefficients, block]);
    check(&R { gauge }, &[packed, coefficients]);
    check(&columns, &[packed, coefficients]);
    let x = &new([2, 1], &[1.0, 2.0]);
    check(&ApplyQ { gauge }, &[packed, coefficients, x]);
}
