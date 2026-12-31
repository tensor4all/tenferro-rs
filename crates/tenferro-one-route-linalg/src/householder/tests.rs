use super::HouseholderQr;
use tenferro_core::tensor::Tensor;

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
